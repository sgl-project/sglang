"""Pool names, PD wire entries and host-stack routing must agree with the
byte layouts and storage keys used by PD peers and HiCache; a request's row
and state slots are bound together."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.managers.req import ReqKvInfo
from sglang.srt.mem_cache.allocator.mamba import MambaSlotAllocator
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.hybrid_cache import hybrid_pool_assembler as hpa
from sglang.srt.mem_cache.kv.decl import MHAGeometry, kv_layer_decls, target_lifetimes
from sglang.srt.mem_cache.kv.layout.mha import MHAHostLayout
from sglang.srt.mem_cache.kv.layout.mla import MLAHostLayout
from sglang.srt.mem_cache.kv.layout.state import StateHostLayout
from sglang.srt.mem_cache.kv.memory.host import page_envelope_pair
from sglang.srt.mem_cache.kv.plan import plan_kv_storage
from sglang.srt.mem_cache.kv.state_storage import StateSlotsExhausted, StateStorage
from sglang.srt.mem_cache.layout.fused_draft import (
    LAYER_FULL,
    LAYER_WINDOW,
    DraftKVGeometry,
    DraftKVProfile,
    DraftLayerSet,
    DraftMLAGeometry,
    PlacementContext,
    place_fused_draft,
)
from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool, ReqToTokenPool
from sglang.srt.mem_cache.static_kv_storage import acquire_rows
from sglang.srt.mem_cache.unified_cache.component_type import (
    ComponentType,
    tree_slot_ids,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.unified_allocator_fixtures import (
    UnifiedGeometry,
    build_unified_bundle,
    setup_allocator_context,
)

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

_P16 = dict(page_size=16, full_tokens=64 * 16, swa_tokens=64 * 16)
CHAINS = {
    "swa": UnifiedGeometry(
        chain="swa", full_layer_ids=(0, 1), swa_layer_ids=(2, 3), **_P16
    ),
    "mamba": UnifiedGeometry(
        chain="mamba", full_layer_ids=(0, 1), state_layer_ids=(2, 3), **_P16
    ),
    "mamba_mla": UnifiedGeometry(
        chain="mamba", full_layer_ids=(0, 1), state_layer_ids=(2, 3), mla=True, **_P16
    ),
    "tri": UnifiedGeometry(
        chain="tri",
        full_layer_ids=(0, 1),
        swa_layer_ids=(2, 3),
        state_layer_ids=(0, 2),
        **_P16,
    ),
}


def _bundle(name):
    setup_allocator_context()
    return build_unified_bundle(CHAINS[name])


class TestPlanNames(CustomTestCase):
    def test_nonzero_pipeline_stage_routes_local_views_and_global_metadata(self):
        for mla in (False, True):
            with self.subTest(mla=mla):
                setup_allocator_context()
                bundle = build_unified_bundle(
                    UnifiedGeometry(
                        chain="mamba",
                        mla=mla,
                        full_layer_ids=(4, 6),
                        state_layer_ids=(5, 7),
                        start_layer=4,
                        end_layer=8,
                        **_P16,
                    )
                )
                storage = bundle.storage
                view = storage.view("full")
                self.assertEqual(view.model_layer_ids, (4, 6))
                self.assertEqual(view.start_layer, 0)
                self.assertEqual(view.get_device_pool_infos()[0].layer_ids, (4, 6))
                first = view.kv_buffer[0] if mla else view.k_buffer[0]
                second = view.kv_buffer[1] if mla else view.k_buffer[1]
                first.fill_(11)
                second.fill_(29)
                route = bundle.token_to_kv_pool.layer_router.layer(6)
                self.assertTrue(torch.all(route.key() == 29))

    def test_window_ends_pair_their_envelopes_only_when_both_are_mha(self):
        """A chain's two ends share one page-envelope host only when each holds
        native MHA page envelopes, the only kind that host captures. A draft
        whose window outlives the target's gets a band of its own at the far
        end: of MHA rows it pairs with the owner, of MLA latents it does not."""
        mha = MHAGeometry(
            head_num=1, head_dim=8, v_head_dim=8, kv_cache_dtype=torch.bfloat16
        )
        decls = kv_layer_decls(
            full_layer_ids=(0, 1),
            full_geometry=mha,
            window_layer_ids=(2, 3),
            window_geometry=mha,
            window=32,
        )

        def ends(draft_geometry):
            placement = None
            if draft_geometry is not None:
                placement = place_fused_draft(
                    profile=DraftKVProfile(
                        num_layers=2,
                        num_depths=1,
                        kinds={
                            LAYER_FULL: DraftLayerSet(
                                layer_ids=(0,), geometry=draft_geometry
                            ),
                            LAYER_WINDOW: DraftLayerSet(
                                layer_ids=(1,), geometry=draft_geometry, window=64
                            ),
                        },
                    ),
                    num_runners=1,
                    ctx=PlacementContext(target_lifetimes=target_lifetimes(decls)),
                    store_dtype=torch.bfloat16,
                    kv_dtype=torch.bfloat16,
                ).placement
            plan = plan_kv_storage(decls, page_size=16, fused_draft=placement)
            return [s.name for s in plan.sub_pools], page_envelope_pair(plan)

        chain = ["window_64", "window_32", "full"]
        self.assertEqual(ends(None), (chain[1:], ("full", "window_32")))
        kv = DraftKVGeometry(head_num=1, head_dim=8, v_head_dim=8)
        self.assertEqual(ends(kv), (chain, ("full", "window_64")))
        latent = DraftMLAGeometry(kv_lora_rank=16, qk_rope_head_dim=8)
        self.assertEqual(ends(latent), (chain, None))

    def test_sub_pools_and_wire_entries_per_chain(self):
        expected = {
            "swa": (("full", "kv", "FULL"), ("window_32", "window_32", "WINDOW_32")),
            "mamba": (("full", "kv", "FULL"), ("mamba", "mamba", "MAMBA")),
            "tri": (
                ("full", "kv", "FULL"),
                ("window_32", "window_32", "WINDOW_32"),
                ("mamba", "mamba", "MAMBA"),
            ),
        }
        wires = {
            "swa": [("window_32", "kv", "swa")],
            "mamba": [("mamba", "state", "mamba")],
            "tri": [("window_32", "kv", "swa"), ("mamba", "state", "mamba")],
        }
        envelopes = {"swa": ("full", "window_32"), "mamba": None, "tri": None}
        for name in ("swa", "mamba", "tri"):
            with self.subTest(chain=name):
                storage = _bundle(name).token_to_kv_pool_allocator.storage
                self.assertEqual(storage.owner, "full")
                self.assertEqual(
                    tuple(
                        (s.name, s.external.host_pool, s.external.tree_component)
                        for s in storage.sub_pools()
                    ),
                    expected[name],
                )
                self.assertEqual(
                    [
                        (e.sub_pool, e.part, e.state_type)
                        for e in storage.wire_entries()
                    ],
                    wires[name],
                )
                self.assertEqual(storage.page_envelope_pair(), envelopes[name])

    def test_tree_slots_in_drive_order(self):
        # What the prefix tree builds for a unified plan: today's component ids,
        # each with its sub-pool's family, in the order it drives their eviction
        # (owner, window, state).
        expected = {
            "swa": (("FULL", "token"), ("WINDOW_32", "window")),
            "mamba": (("FULL", "token"), ("MAMBA", "state")),
            "tri": (("FULL", "token"), ("WINDOW_32", "window"), ("MAMBA", "state")),
        }
        for name, slots in expected.items():
            with self.subTest(chain=name):
                storage = _bundle(name).token_to_kv_pool_allocator.storage
                self.assertEqual(
                    tuple((s.component, s.family) for s in storage.tree_slots()),
                    slots,
                )

    def test_static_tree_slots_follow_the_pool_shape(self):
        from sglang.srt.mem_cache.static_kv_storage import (
            StaticKVStorage,
            StaticPoolShape,
        )

        cases = {
            (False, False): (("FULL", "token"),),
            (True, False): (("FULL", "token"), ("SWA", "window")),
            (False, True): (("FULL", "token"), ("MAMBA", "state")),
            (True, True): (("FULL", "token"), ("SWA", "window"), ("MAMBA", "state")),
        }
        for (has_window, has_state), slots in cases.items():
            with self.subTest(has_window=has_window, has_state=has_state):
                storage = StaticKVStorage(
                    None,
                    None,
                    shape=StaticPoolShape(
                        has_window=has_window, has_state=has_state, token_capacity=1
                    ),
                )
                self.assertEqual(
                    tuple((s.component, s.family) for s in storage.tree_slots()),
                    slots,
                )

    def test_a_later_shape_keeps_the_tree_fields_it_leaves_out(self):
        """The prefix tree binds its window and checkpoint interval, the
        scheduler the capacities afterwards: the tree's slots stay."""
        from sglang.srt.mem_cache.static_kv_storage import (
            StaticKVStorage,
            StaticPoolShape,
        )

        storage = StaticKVStorage(None, None)
        storage.bind_shape(
            StaticPoolShape(
                has_window=True,
                has_state=True,
                token_capacity=8,
                window=128,
                checkpoint_interval=64,
            )
        )
        tree = storage.tree_slots()
        storage.bind_shape(
            StaticPoolShape(
                has_window=True,
                has_state=True,
                token_capacity=16,
                full_tokens_per_layer=16,
                swa_tokens_per_layer=4,
            )
        )
        self.assertEqual(storage.tree_slots(), tree)
        self.assertEqual(tree[1].window, 128)
        self.assertEqual(tree[2].checkpoint_interval, 64)
        self.assertEqual(storage._shape.token_capacity, 16)
        self.assertEqual(storage._shape.swa_tokens_per_layer, 4)

    def test_static_tree_components_map_to_their_sub_pools(self):
        from sglang.srt.mem_cache.static_kv_storage import (
            StaticKVStorage,
            StaticPoolShape,
        )

        storage = StaticKVStorage(
            None,
            None,
            shape=StaticPoolShape(has_window=True, has_state=True, token_capacity=1),
        )
        self.assertEqual(storage.tree_sub_pool("FULL"), "kv")
        self.assertEqual(storage.tree_sub_pool("SWA"), "swa")
        self.assertEqual(storage.tree_sub_pool("MAMBA"), "mamba")
        # A window slot under another name holds the one window's rows; a
        # slot of no family the storage keeps has no sub-pool.
        self.assertEqual(storage.tree_sub_pool("CUSTOM_WINDOW", family="window"), "swa")
        with self.assertRaises(KeyError):
            storage.tree_sub_pool("CUSTOM_WINDOW")
        with self.assertRaises(KeyError):
            storage.tree_sub_pool("C128", family="block")

    def test_layer_indices_follow_the_pool_routes(self):
        for name in CHAINS:
            with self.subTest(chain=name):
                bundle = _bundle(name)
                storage = bundle.token_to_kv_pool_allocator.storage
                router = bundle.token_to_kv_pool.layer_router
                for s in storage.sub_pools():
                    if s.holds_state:
                        expected = bundle.token_to_kv_pool_allocator.state.layer_map
                    else:
                        expected = {
                            layer_id: router.route(layer_id).index
                            for layer_id in router.sub_pool(s.name).layer_ids
                        }
                    self.assertEqual(s.layer_indices, expected)


class TestHostSizing(CustomTestCase):
    def test_plan_sizes_match_the_pool_views(self):
        from sglang.srt.mem_cache import hicache_auto_size as sizing

        for name in CHAINS:
            with self.subTest(chain=name):
                bundle = _bundle(name)
                allocator = bundle.token_to_kv_pool_allocator
                params = SimpleNamespace(
                    token_to_kv_pool_allocator=allocator,
                    req_to_token_pool=getattr(bundle, "req_to_token_pool", None),
                    mtp_draft_device_pools=(),
                )
                by_plan = sizing._estimate_hicache_bytes(params, None)
                with patch.object(allocator, "storage", None):
                    by_views = sizing._estimate_hicache_bytes(params, None)
                self.assertEqual(by_plan, by_views)


class _RecordingCache:
    def __init__(self, bundle, components):
        self.token_to_kv_pool_allocator = bundle.token_to_kv_pool_allocator
        self.page_size = CHAINS["swa"].page_size
        self.components = {c: None for c in components}
        self.calls = []

    def evict_host(self, n, component):
        self.calls.append(("host", n, component))

    def evict_for_alloc(self, params):
        self.calls.append(("device", params))


class _Group:
    """A host pool group that only holds its entries; the recorded host pools
    carry none of the buffers a real group checks."""

    def __init__(self, entries):
        self.entry_map = {}
        for entry in entries:
            self.add_entry(entry)

    def add_entry(self, entry):
        self.entry_map[entry.name] = entry

    def get_pool(self, name):
        return self.entry_map[name].host_pool


def _host_pool_recorders():
    """Host pool builders that record what they were asked for."""

    def host(layout, options, *, draft_buffer_infos=()):
        return SimpleNamespace(
            host_layout=layout,
            page_size=options.page_size,
            host_size=options.size,
            layout=options.layout,
            drafts=draft_buffer_infos,
        )

    def envelope_pair(*, device_pools, pool_names=("full", "swa"), **kwargs):
        assert not kwargs.pop("mtp_draft_device_pools", ())
        return tuple(
            SimpleNamespace(kind="envelope", device_pool=p, name=n, **kwargs)
            for p, n in zip(device_pools, pool_names)
        )

    return host, envelope_pair


class TestHostStack(CustomTestCase):
    def _build(self, name, *, backend):
        bundle = _bundle(name)
        allocator = bundle.token_to_kv_pool_allocator
        # The tree's components, numbered as the storage's slots number them.
        cache = _RecordingCache(
            bundle, tree_slot_ids(allocator.storage.tree_slots()).values()
        )
        params = SimpleNamespace(
            token_to_kv_pool_allocator=allocator,
            req_to_token_pool=getattr(bundle, "req_to_token_pool", None),
            page_size=CHAINS[name].page_size,
            tp_cache_group="tp",
            attn_cp_cache_group="attn_cp",
            attn_tp_cache_group="attn_tp",
            pp_cache_group="pp",
            mtp_draft_device_pools=(),
            mtp_draft_mamba_pools=(),
        )
        memory = SimpleNamespace(
            hicache_ratio=2.0,
            hicache_size=0,
            hicache_mem_layout="page_first",
            hicache_storage_backend=backend,
            hicache_write_policy="write_through",
            hicache_io_backend="kernel",
            hicache_host_memory_mode="default",
        )
        controller = {}

        def record(self, *args, **kwargs):
            controller.update(kwargs, args=args)

        host, pair = _host_pool_recorders()
        with (
            patch.object(hpa, "get_memory", return_value=memory),
            patch.object(MHAHostLayout, "build", host),
            patch.object(MLAHostLayout, "build", host),
            patch.object(StateHostLayout, "build", host),
            patch.object(
                hpa.UnifiedPageEnvelopeHostPool,
                "build_hybrid_swa_pool_pair",
                side_effect=pair,
            ),
            patch.object(hpa, "_get_allocator_type", return_value="default"),
            patch.object(hpa, "HostPoolGroup", _Group),
            patch.object(hpa.HybridCacheController, "__init__", record),
        ):
            result = hpa.build_unified_host_stack(
                storage=allocator.storage,
                params=params,
                cache=cache,
                load_cache_event=None,
                storage_backend=backend,
            )
        return result, controller, cache

    def test_window_ends_share_a_page_envelope_backing(self):
        result, controller, cache = self._build("swa", backend=None)
        storage = cache.token_to_kv_pool_allocator.storage
        kv, swa = result.host_pool_group.entry_map.values()
        self.assertEqual((kv.name, swa.name), (PoolName.KV, "window_32"))
        for entry, sub_pool in ((kv, "full"), (swa, "window_32")):
            self.assertEqual(entry.host_pool.kind, "envelope")
            self.assertEqual(entry.host_pool.name, sub_pool)
            self.assertIs(entry.host_pool.device_pool, storage.view(sub_pool))
        # Each side's host pressure evicts its own tree component.
        window = tree_slot_ids(storage.tree_slots())["WINDOW_32"]
        for entry, component in ((kv, ComponentType.FULL), (swa, window)):
            cache.calls.clear()
            entry.host_evict_fn(3)
            self.assertEqual(cache.calls, [("host", 3, component)])
        self.assertIsNone(kv.device_evict_fn)
        cache.calls.clear()
        swa.device_evict_fn(1 << 30)
        ((kind, params),) = cache.calls
        self.assertEqual(kind, "device")
        self.assertGreater(sum(params.window_tokens.values()), 0)
        self.assertEqual(controller["transfer_layer_id_max"], 4)

    def test_host_transfers_translate_through_the_storage(self):
        """A host copy maps the controller's ids to rows through the storage's
        id spaces, carried on its entry: the owner's and the state's ids are
        virtual, and a window's are the owner's token ids, so every copy
        translates when it is submitted. The views hold no allocator callable."""
        for name in ("swa", "mamba", "tri"):
            with self.subTest(chain=name):
                result, _, cache = self._build(name, backend=None)
                allocator = cache.token_to_kv_pool_allocator
                storage = allocator.storage
                expected = {
                    storage.owner: allocator.full_attn_allocator.ids.translate,
                    "mamba": None
                    if allocator.state is None
                    else allocator.state.slots.translate,
                }
                owner_ids = allocator.alloc(2 * allocator.page_size)
                by_view = {
                    id(storage.view(s.name)): s.name for s in storage.sub_pools()
                }
                seen = set()
                for entry in result.host_pool_group.entry_map.values():
                    sub_pool = by_view[id(entry.device_pool)]
                    seen.add(sub_pool)
                    if sub_pool == "window_32":
                        self.assertTrue(
                            torch.equal(
                                entry.device_translate(owner_ids),
                                storage.window_ids("window_32", owner_ids),
                            )
                        )
                        continue
                    self.assertEqual(entry.device_translate, expected[sub_pool])
                    self.assertEqual(entry.device_translate, storage.host_ids(sub_pool))
                self.assertEqual(seen, set(storage.sub_pool_names()))


def _table(rows: int) -> HybridReqToTokenPool:
    """The request table's rows and slot columns, with two tracking slots per
    request (the extra buffer, not lazy)."""
    table = object.__new__(HybridReqToTokenPool)
    ReqToTokenPool.__init__(
        table, size=rows, row_width=8, device="cpu", enable_memory_saver=False
    )
    table.enable_mamba_extra_buffer = True
    table.enable_mamba_extra_buffer_lazy = False
    table.mamba_ping_pong_track_buffer_size = 2
    table.mamba_initial_tracking_slots = 2
    table.req_index_to_mamba_index_mapping = torch.zeros(rows + 1, dtype=torch.int32)
    table.req_index_to_mamba_ping_pong_track_buffer_mapping = torch.zeros(
        (rows + 1, 2), dtype=torch.int64
    )
    return table


def _state(slots: int) -> StateStorage:
    return StateStorage(
        sub_pool="mamba",
        pool=SimpleNamespace(
            replayssm_spec_write_pos=None, replayssm_write_pos=None, size=slots
        ),
        slots=MambaSlotAllocator(slots, "cpu"),
        layer_map={0: 0},
        short_conv_pool=None,
        ngram_pool=None,
    )


class TestStateAcquire(CustomTestCase):
    def test_running_out_of_state_slots_gives_back_rows_and_slots(self):
        """Each request takes a state slot and two tracking slots. With slots
        for one request and a half, the second runs out after the first got
        all three: the rows bound for both and the slots handed out go back,
        so a failed admission leaves the pools as it found them."""
        table, state = _table(rows=4), _state(slots=5)
        reqs = [SimpleNamespace(kv=ReqKvInfo()) for _ in range(2)]

        with self.assertRaises(StateSlotsExhausted):
            acquire_rows(table, state, reqs)

        self.assertEqual(table.available_size(), 4)
        self.assertEqual(state.slots.available_size(), 5)
        for req in reqs:
            self.assertIsNone(req.kv.req_pool_idx)
            self.assertIsNone(req.kv.mamba_pool_idx)
            self.assertIsNone(req.kv.mamba_ping_pong_track_buffer)

    def test_a_request_keeps_the_state_slot_it_holds(self):
        """A radix hit arrives holding its state slot: acquire binds a row and
        tracking slots, writes the held slot into the table, and takes no new
        state slot for it."""
        table, state = _table(rows=4), _state(slots=5)
        held = state.slots.alloc(1)
        req = SimpleNamespace(kv=ReqKvInfo(mamba_pool_idx=held[0]))

        (row,) = acquire_rows(table, state, [req])

        self.assertEqual(int(table.req_index_to_mamba_index_mapping[row]), int(held))
        self.assertEqual(state.slots.available_size(), 2)


if __name__ == "__main__":
    unittest.main()
