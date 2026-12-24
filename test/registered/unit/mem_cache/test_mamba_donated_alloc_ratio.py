"""CPU-only unit tests for the mamba pool ratio vs the prefill->decode peak.

Pins the sizing invariant behind MAMBA_CACHE_SIZE_MAX_RUNNING_REQUESTS_RATIO:
at the first checkpoint, a request still holds its admission-locked
matched-prefix mamba (protected) plus its own COW slot, and then allocates a
donated slot. With N distinct-prefix requests that peak is N own + N locked +
1 donated. An effective ratio of 2 (pool = 2N) leaves no evictable victim and
the optional donation is skipped; ratio 3 (pool = 3N) has headroom. Once decode's
skip_mamba leaves the matched prefix evictable, even ratio 2 recovers via
eviction -- which is why the peak, not the decode steady state, sets the floor.
"""

import unittest
from array import array
from contextlib import ExitStack
from types import MethodType, SimpleNamespace
from unittest.mock import Mock, PropertyMock, call, patch

import torch

from sglang.srt.managers.req import Req
from sglang.srt.mem_cache.base_prefix_cache import (
    DecLockRefParams,
    IncLockRefResult,
    InsertParams,
    InsertResult,
    MatchPrefixParams,
    TreeLock,
)
from sglang.srt.mem_cache.common import checkpoint_kv_cache
from sglang.srt.mem_cache.kv.alloc.demand import KVDemand
from sglang.srt.mem_cache.kv.plan import TREE_STATE, TREE_TOKEN, TREE_WINDOW
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.static_kv_storage import acquire_rows, kv_storage_of
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_cache.components.mamba import MambaComponent
from sglang.srt.mem_cache.unified_cache.unified_tree_core import (
    UnifiedTreeCore,
    UnifiedTreeNode,
)
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.speculative.verify_progress import VerifyProgress
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kits.unified_radix_cache.config import CacheConfig
from sglang.test.kits.unified_radix_cache.fixtures import build_fixture
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

N = 4  # concurrent distinct-prefix requests


class _BoundedMambaAllocator:
    """Fixed-capacity slot allocator; alloc returns None once exhausted."""

    def __init__(self, size: int):
        self.free_ids = list(range(size))

    def alloc(self, n: int):
        if len(self.free_ids) < n:
            return None
        return torch.tensor([self.free_ids.pop() for _ in range(n)], dtype=torch.int64)

    def free(self, value: torch.Tensor):
        self.free_ids.extend(int(v) for v in value.tolist())


class _RatioCache:
    tree_components = (ComponentType.FULL, ComponentType.MAMBA)

    def __init__(self, pool_size: int):
        self.root_node = UnifiedTreeNode(self.tree_components)
        self.allocator = _BoundedMambaAllocator(pool_size)
        self.token_to_kv_pool_allocator = SimpleNamespace(
            state_slots=self.allocator, storage=None
        )
        self.component_evictable_size_ = {ComponentType.MAMBA: 0}
        self.component_protected_size_ = {ComponentType.MAMBA: 0}
        self.prefix_nodes = []
        self.alloc_evict_params = []

    def kv_storage(self):
        # Static pools: the component's slot takes reach the bounded allocator.
        return kv_storage_of(None, self.token_to_kv_pool_allocator)

    def evict_for_alloc(self, params: KVDemand):
        self.alloc_evict_params.append(params)
        need = params.state_slots
        for node in list(self.prefix_nodes):
            if need <= 0:
                break
            cd = node.component_data[ComponentType.MAMBA]
            if cd.lock_ref == 0 and cd.value is not None:
                self.allocator.free(cd.value)
                self.component_evictable_size_[ComponentType.MAMBA] -= len(cd.value)
                cd.value = None
                self.prefix_nodes.remove(node)
                need -= 1


def _build_peak(pool_size: int, lock_prefixes: bool):
    """N own slots + N matched-prefix snapshots, then return the component ready
    to allocate one donated slot. Prefix snapshots are locked (protected,
    prefill peak) or left evictable (decode steady state after skip_mamba)."""
    cache = _RatioCache(pool_size)
    component = object.__new__(MambaComponent)
    component.cache = cache
    # The TreeCore owns the tree member-var state the component reads through.
    component.tree_core = cache
    component.component_type = ComponentType.MAMBA
    component.host_only_checkpoint = False
    component.checkpoints_level = 3

    owned = [cache.allocator.alloc(1) for _ in range(N)]
    assert all(s is not None for s in owned)

    for _ in range(N):
        node = UnifiedTreeNode(cache.tree_components)
        slot = cache.allocator.alloc(1)
        assert slot is not None
        node.component_data[ComponentType.MAMBA].value = slot
        cache.component_evictable_size_[ComponentType.MAMBA] += len(slot)
        cache.prefix_nodes.append(node)
        if lock_prefixes:
            component.acquire_component_lock(node, IncLockRefResult())

    return component, cache, owned


class TestMambaRatioEnvGate(CustomTestCase):
    """SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK gates the pool ratio: off restores the
    original base 3 (overlap 5, lazy 4, no_buffer 3), on drops the base to 2
    (overlap 4, lazy 3) while no_buffer stays 3. Guards the flag wiring so the
    ratio can never drift out of sync with whether the decode lock is skipped."""

    @staticmethod
    def _ratio(*, extra_buffer, lazy, disable_overlap, skip, host_only=False):
        from sglang.srt.environ import envs
        from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator

        fake = SimpleNamespace(server_args=SimpleNamespace())
        # Every input is a published leaf now: the extra-buffer predicates read
        # the radix-cache strategy off the bags, so the fixture publishes the
        # strategy that produces the combination under test.
        strategy = (
            "extra_buffer_lazy"
            if lazy
            else "extra_buffer"
            if extra_buffer
            else "no_buffer"
        )
        from sglang.srt import runtime_context as rc

        with (
            envs.SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK.override(skip),
            envs.SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT.override(host_only),
        ):
            with rc.get_context().override_server_args(
                disable_radix_cache=False,
                disable_overlap_schedule=disable_overlap,
                mamba_radix_cache_strategy=strategy,
                enable_hierarchical_cache=host_only,
            ):
                return KVCacheConfigurator._calculate_mamba_ratio(fake)

    def test_lazy_donation_releases_only_its_prefix_state(self):
        from sglang.srt import runtime_context as rc

        for slots_per_req in (3, 4):
            with self.subTest(slots_per_req=slots_per_req):
                component, cache, _ = _build_peak(slots_per_req * N, lock_prefixes=True)
                cache.allocator.alloc((slots_per_req - 2) * N)
                nodes = {node.id: node for node in cache.prefix_nodes}
                full = _RecordingComp(ComponentType.FULL, 2)
                cache.components = (full, component)
                cache.node_by_id = nodes.__getitem__
                cache._assert_receipt_anchor = UnifiedTreeCore._assert_receipt_anchor
                cache._update_evictable_leaf_sets = lambda _: None
                cache._release_components = MethodType(
                    UnifiedTreeCore._release_components, cache
                )
                cache.dec_lock_ref = MethodType(UnifiedTreeCore.dec_lock_ref, cache)
                with rc.get_context().override_server_args(
                    disable_radix_cache=False,
                    mamba_radix_cache_strategy="extra_buffer_lazy",
                ):
                    for node in nodes.values():
                        req = SimpleNamespace(
                            lock=TreeLock(node.id, DecLockRefParams(node_id=node.id))
                        )
                        released = len(full.released)
                        self.assertEqual(cache.allocator.free_ids, [])
                        self.assertIsNotNone(component._alloc_mamba_slot(req))
                        self.assertEqual(
                            node.component_data[ComponentType.MAMBA].lock_ref, 0
                        )
                        self.assertEqual(
                            req.lock.receipt.skipped_lock_components,
                            (ComponentType.MAMBA,),
                        )
                        self.assertEqual(len(full.released), released)
                        cache.dec_lock_ref(req.lock.node, req.lock.receipt)
                        self.assertEqual(len(full.released), released + 1)
                    self.assertEqual(len(full.released), N)

    def _cleanup(self, *, host_only: bool, mamba_exist: bool):
        from sglang.srt.mem_cache.base_prefix_cache import InsertParams, InsertResult

        freed = []

        class _Storage:
            def quantizes_checkpoints(self, sub_pool):
                return False

            def tree_sub_pool(self, name, *, family=None):
                return name

            def release_state(self, sub_pool, req, keep=None):
                freed.append(req)

        component = object.__new__(MambaComponent)
        component.host_only_checkpoint = host_only
        component.cache = SimpleNamespace(
            kv_storage=lambda: _Storage(),
            enable_mamba_extra_buffer=False,
        )
        req = SimpleNamespace()
        component.cleanup_after_caching_req(
            req,
            is_finished=True,
            insert_result=InsertResult(prefix_len=0, mamba_exist=mamba_exist),
            insert_params=InsertParams(),
        )
        return freed, req

    def test_host_only_no_buffer_frees_the_request_slot(self):
        freed, req = self._cleanup(host_only=True, mamba_exist=False)
        self.assertEqual(freed, [req])


class _RecordingComp:
    """Fake tree component: records the dec params it is asked to release with."""

    def __init__(self, component_type, priority):
        self.component_type = component_type
        self._priority = priority
        self.released = []

    def eviction_priority(self, is_leaf):
        return self._priority

    def release_component_lock(self, node, params, lock_host=False):
        self.released.append(params)

    def release_window_lock(  # SWA only
        self, node, swa_uuid_for_lock, device_frees, host_frees, cache_actions
    ):
        pass


class TestDecSwaLockSkip(CustomTestCase):
    """dec_swa_lock_only early-releases SWA plus co-located lower-tier (Mamba)
    locks. On a node whose acquire skipped Mamba (decode hold), the release
    must skip it too, else it drops a mamba lock it never took -- another
    request's, on a shared FULL+SWA+MAMBA node (Inkling). Guards the contract
    without booting a 3-component model."""

    def _run(self, skipped_lock_components):
        # internal-node priority: full=2 > swa=1 > mamba=0
        full = _RecordingComp(ComponentType.FULL, 2)
        swa = _RecordingComp(ComponentType.SWA, 1)
        mamba = _RecordingComp(ComponentType.MAMBA, 0)
        node = SimpleNamespace(id=7)
        slot_ids = {
            TREE_TOKEN: ComponentType.FULL,
            TREE_WINDOW: ComponentType.SWA,
            TREE_STATE: ComponentType.MAMBA,
        }
        components_by_type = {ComponentType.SWA: swa}
        tree_core = SimpleNamespace(
            root_node=object(),
            components=(full, swa, mamba),
            components_by_type=components_by_type,
            slot_id=slot_ids.get,
            component_of=lambda family: components_by_type.get(slot_ids.get(family)),
            node_by_id=lambda node_id: node,
            _assert_receipt_anchor=UnifiedTreeCore._assert_receipt_anchor,
        )
        UnifiedTreeCore.dec_swa_lock_only(
            tree_core,
            node.id,
            DecLockRefParams(
                node_id=node.id,
                skipped_lock_components=skipped_lock_components,
                component_lock_uuids={ComponentType.SWA: None},
            ),
        )
        return full, mamba

    def test_unlocked_mamba_is_not_released(self):
        full, mamba = self._run(skipped_lock_components=(ComponentType.MAMBA,))
        # mamba took no lock at acquire, so the early release skips it too
        self.assertEqual(mamba.released, [])
        # full (above swa) is never touched
        self.assertEqual(full.released, [])

    def test_lower_tier_released_when_locked(self):
        full, mamba = self._run(skipped_lock_components=())
        self.assertEqual(len(mamba.released), 1)
        self.assertEqual(full.released, [])


class TestMambaDonatedAllocRatio(CustomTestCase):
    def test_prefill_peak_ratio2_exhausts_pool(self):
        # pool = 2N, all N prefixes admission-locked: no evictable victim.
        component, cache, _ = _build_peak(pool_size=2 * N, lock_prefixes=True)
        self.assertIsNone(component._try_alloc_mamba_slot())
        with self.assertRaisesRegex(AssertionError, "Can not alloc mamba cache"):
            component._alloc_mamba_slot()
        self.assertEqual(cache.alloc_evict_params, [KVDemand(state_slots=1)] * 2)

    def test_unfinished_checkpoint_skips_donation_when_all_states_locked(self):
        for extra_buffer, quantized in ((True, False), (True, True), (False, False)):
            with self.subTest(extra_buffer=extra_buffer, quantized=quantized):
                component, cache, owned = _build_peak(
                    pool_size=2 * N, lock_prefixes=True
                )
                cache.enable_mamba_extra_buffer = extra_buffer
                req = SimpleNamespace(
                    kv=SimpleNamespace(
                        mamba_last_track_seqlen=8, mamba_pool_idx=owned[0]
                    ),
                    lock=None,
                    bidir_prefix_len=-1,
                )
                params = InsertParams()

                with (
                    patch.object(
                        MambaComponent,
                        "quantizes_checkpoints",
                        new_callable=PropertyMock,
                        return_value=quantized,
                    ),
                    patch(
                        "sglang.srt.mem_cache.unified_cache.components.mamba.get_exec",
                        return_value=SimpleNamespace(
                            mamba=SimpleNamespace(enable_mamba_extra_buffer_lazy=False)
                        ),
                    ),
                ):
                    self.assertEqual(
                        component.prepare_for_caching_req(
                            req, params, 8, is_finished=False
                        ),
                        0,
                    )

                self.assertIsNone(params.mamba_value)
                self.assertEqual(req.kv.mamba_last_track_seqlen, 8)
                self.assertTrue(torch.equal(req.kv.mamba_pool_idx, owned[0]))
                self.assertEqual(len(cache.prefix_nodes), N)
                self.assertEqual(cache.allocator.free_ids, [])
                self.assertEqual(cache.alloc_evict_params, [KVDemand(state_slots=1)])

    def test_prefill_peak_ratio3_has_headroom(self):
        # pool = 3N: N free slots remain after own + locked prefix.
        component, cache, _ = _build_peak(pool_size=3 * N, lock_prefixes=True)
        slot = component._try_alloc_mamba_slot()
        self.assertIsNotNone(slot)
        self.assertEqual(cache.component_protected_size_[ComponentType.MAMBA], N)

    def test_decode_steady_evictable_prefix_ratio2_ok(self):
        # pool = 2N but the matched prefixes are evictable (skip_mamba on decode):
        # eviction reclaims a victim, so even ratio 2 serves the donated alloc.
        component, cache, _ = _build_peak(pool_size=2 * N, lock_prefixes=False)
        slot = component._try_alloc_mamba_slot()
        self.assertIsNotNone(slot)
        self.assertEqual(len(cache.prefix_nodes), N - 1)
        self.assertEqual(cache.alloc_evict_params, [KVDemand(state_slots=1)])


class TestMambaDonationCheckpointIntegration(CustomTestCase):
    """Exercise the running-chunk checkpoint with real cache pools."""

    cfg = CacheConfig(
        page_size=4,
        components=(ComponentType.FULL, ComponentType.MAMBA),
        enable_mamba_extra_buffer=True,
        kv_size=64,
        max_context_len=64,
        mamba_cache_size=8,
    )

    @staticmethod
    def _req(rid: str, tokens: list[int]) -> Req:
        return Req(
            rid=rid,
            origin_input_text="",
            origin_input_ids=array("q", tokens),
            sampling_params=SamplingParams(temperature=0, max_new_tokens=1),
        )

    def test_locked_pool_skips_checkpoint_then_recovers(self):
        # build_fixture defaults to an accelerator, but this test uses CPU tensors.
        with patch(
            "sglang.test.kits.unified_radix_cache.fixtures.get_device",
            return_value="cpu",
        ):
            cache, allocator, pool = build_fixture(self.cfg, mamba_cache_chunk_size=4)

        prefix = list(range(100, 108))
        seed = self._req("seed", [])
        acquire_rows(pool, pool.state, [seed])
        cache.insert(
            InsertParams(
                key=RadixKey(array("q", prefix)),
                value=allocator.alloc(len(prefix)),
                mamba_value=seed.kv.mamba_pool_idx.unsqueeze(0),
            )
        )
        prefix_node = cache.match_prefix(
            MatchPrefixParams(key=RadixKey(array("q", prefix)))
        ).last_device_node
        prefix_lock = cache.lock(prefix_node)

        tokens = list(range(1, 9))
        req = self._req("running", tokens)
        acquire_rows(pool, pool.state, [req])
        req.output_ids = array("q")
        req.refresh_fill_ids()
        req.kv.kv_committed_len = len(tokens)
        req.kv.kv_allocated_len = len(tokens)
        req.kv.cache_protected_len = 0
        req.kv.mamba_last_track_seqlen = len(tokens)
        pool.write(
            (req.kv.req_pool_idx, slice(0, len(tokens))),
            allocator.alloc(len(tokens)),
        )
        req.last_node = cache.root_node_handle()
        req.lock = None
        req.extend_end = len(tokens)

        held = []
        while (slot := pool.mamba_allocator.alloc(1)) is not None:
            held.append(slot)
        ping_pong = req.kv.mamba_ping_pong_track_buffer.clone()

        checkpoint_kv_cache(req, cache)

        match = cache.match_prefix(MatchPrefixParams(key=RadixKey(array("q", tokens))))
        self.assertEqual(match.device_prefix_len, 0)
        self.assertEqual(req.prefix_len, len(tokens))
        self.assertTrue(torch.equal(req.kv.mamba_ping_pong_track_buffer, ping_pong))
        self.assertIsNone(pool.mamba_allocator.alloc(1))
        cache.sanity_check()

        pool.mamba_allocator.free(held.pop())
        req.kv.mamba_last_track_seqlen = len(tokens)
        cache.checkpoint(req, up_to=len(tokens))

        match = cache.match_prefix(MatchPrefixParams(key=RadixKey(array("q", tokens))))
        self.assertEqual(match.device_prefix_len, len(tokens))
        cache.unlock(req.lock)
        cache.unlock(prefix_lock)
        cache.sanity_check()


class TestPPMambaPoolSizing(CustomTestCase):
    """A PP rank only allocates mamba state for its own [start_layer, end_layer)
    slice, so charging it for the whole model's layers starves the pool. Sizing
    uses the largest per-stage share, which also keeps every rank on the same
    pool size (and hence the same max_running_requests / pp_max_micro_batch_size)
    without a collective."""

    # Kimi-K3 shaped: 93 layers, linear attention everywhere except every 4th and
    # the last, so the 69 mamba layers split unevenly over 8 stages (9 or 8 each).
    TOTAL_LAYERS = 93
    MAMBA_LAYERS = [i for i in range(93) if (i + 1) % 4 != 0 and i <= 90]
    BUDGET_GB = 8.0

    @classmethod
    def _cache_params(cls):
        from sglang.srt.configs.mamba_utils import (
            Mamba2CacheParams,
            Mamba2StateDType,
            Mamba2StateShape,
        )

        shape = Mamba2StateShape(
            conv=[(4096, 3)],
            temporal=(64, 128, 128),
            intermediate_size=0,
            conv_dim=0,
            ssm_state_size=0,
            num_heads=0,
            head_dim=0,
            state_size=0,
            conv_kernel=0,
            num_k_heads_per_tp=8,
        )
        return Mamba2CacheParams(
            shape=shape,
            dtype=Mamba2StateDType(conv=torch.bfloat16, temporal=torch.float32),
            layers=list(cls.MAMBA_LAYERS),
        )

    @classmethod
    def _mamba_budget_bytes(cls):
        """The byte budget the solve hands the state pool: the mamba share of
        the rest-memory, at the fixture's mamba_full_memory_ratio of 0.5."""
        return cls.BUDGET_GB * (0.5 / 1.5) * (1 << 30)

    @classmethod
    def _pool_size(cls, pp_rank, pp_size, fused_state_entry=None):
        from sglang.srt import runtime_context as rc
        from sglang.srt.distributed.utils import get_pp_indices
        from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
        from sglang.srt.runtime_context import get_schedule

        params = cls._cache_params()
        start, end = get_pp_indices(cls.TOTAL_LAYERS, pp_rank, pp_size)
        fake = SimpleNamespace(
            mambaish_config=SimpleNamespace(mamba2_cache_params=params),
            extra_mamba_cache_bytes_per_req=0,
            extra_mamba_cache_bytes_per_request_row=0,
            _req_pool_pre_alloc_size=lambda: 0,
            fused_entry_bytes=lambda name: (
                fused_state_entry if name == "mamba" else None
            ),
            server_args=SimpleNamespace(),
            spec_algorithm=SimpleNamespace(is_none=lambda: True),
            layer_info=SimpleNamespace(start_layer=start, end_layer=end),
            attn_dp_size=1,
            pp_size=pp_size,
            hybrid_gdn_config=None,
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(), num_hidden_layers=cls.TOTAL_LAYERS
            ),
            post_capture_mamba_active=False,
        )
        for name in ("_replayssm_spec_model", "_mamba2_replayssm_spec"):
            setattr(fake, name, MethodType(getattr(KVCacheConfigurator, name), fake))
        with rc.get_context().override_server_args(
            disable_radix_cache=False,
            max_mamba_cache_size=None,
            max_running_requests=None,
            mamba_full_memory_ratio=0.5,
            enable_linear_replayssm_spec=False,
        ):
            KVCacheConfigurator._handle_max_mamba_cache(fake, cls.BUDGET_GB)
            return get_schedule().max_mamba_cache_size

    def test_a_fused_state_entry_is_priced_per_slot(self):
        """With a draft state block fused into every state slot, the unified
        factory carves out K x the FUSED entry; the solve must size K from
        that entry, or the buffer over-commits by K x (fused - host) bytes.

        The fused entry is the host's block plus the draft's, so it is always
        WIDER than the per-request cost the unfused solve prices -- hence
        fewer slots, never more. Deriving it from `mamba_cache_per_req` keeps
        that ordering true; a hard-coded constant silently inverted it.
        """
        host_per_req = self._cache_params().mamba_cache_per_req
        fused_entry = host_per_req + host_per_req // 4  # host + a draft block
        budget_bytes = self._mamba_budget_bytes()

        unfused = self._pool_size(0, 1)
        fused = self._pool_size(0, 1, fused_state_entry=fused_entry)

        self.assertEqual(unfused, int((budget_bytes - host_per_req) // host_per_req))
        self.assertEqual(fused, int((budget_bytes - fused_entry) // fused_entry))
        self.assertLess(fused, unfused)

    def test_stage_is_not_charged_for_the_whole_model(self):
        solo = self._pool_size(0, 1)
        staged = self._pool_size(0, 8)
        # The busiest stage holds 9 of the 69 mamba layers, so it should fit
        # roughly 69/9 more slots than a rank holding all of them. pp_size=1 is
        # unchanged: that rank does hold every layer.
        self.assertGreater(staged, solo * 5)

    def test_every_stage_agrees_on_the_pool_size(self):
        sizes = {self._pool_size(r, 8) for r in range(8)}
        self.assertEqual(
            len(sizes), 1, f"per-rank pool sizes diverged: {sorted(sizes)}"
        )


class TestExtraMambaCacheSizing(CustomTestCase):
    @staticmethod
    def _size(
        extra_bytes,
        *,
        row_bytes=0,
        pp_size=1,
        dp_size=1,
        draft_tokens=None,
        tuple_bytes_per_req=None,
        pp_spec=False,
        gdn=False,
        total_mib=120,
        post_capture=False,
        **schedule,
    ):
        from sglang.srt import runtime_context as rc
        from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
        from sglang.srt.runtime_context import get_schedule

        fake = SimpleNamespace(
            mambaish_config=SimpleNamespace(
                mamba2_cache_params=SimpleNamespace(
                    layers=[0, 1, 2, 3],
                    mamba_cache_per_req=4 << 20,
                    replayssm_ring_bytes_per_req=lambda record_len: 0,
                    is_mamba2_ssd=False,
                )
            ),
            extra_mamba_cache_bytes_per_req=extra_bytes,
            extra_mamba_cache_bytes_per_request_row=row_bytes,
            _req_pool_pre_alloc_size=lambda: 3,
            allocate_intermediate_ssm=True,
            fused_entry_bytes=lambda name: None,
            spec_algorithm=SimpleNamespace(is_none=lambda: draft_tokens is None),
            attn_dp_size=dp_size,
            pp_size=pp_size,
            model_config=SimpleNamespace(num_hidden_layers=4),
            _calculate_mamba_ratio=lambda: 2,
            _linear_lossless_verify_enabled=lambda: tuple_bytes_per_req is not None,
            hybrid_gdn_config=object() if gdn else None,
            hybrid_kda_config=None,
            post_capture_mamba_active=post_capture,
        )
        fake._spec_intermediate_bytes = MethodType(
            KVCacheConfigurator._spec_intermediate_bytes, fake
        )
        for name in ("_replayssm_spec_model", "_mamba2_replayssm_spec"):
            setattr(fake, name, MethodType(getattr(KVCacheConfigurator, name), fake))
        args = dict(
            disable_radix_cache=False,
            max_mamba_cache_size=None,
            max_running_requests=256 if draft_tokens is not None else None,
            mamba_full_memory_ratio=0.5,
            enable_linear_replayssm_spec=False,
            speculative_num_draft_tokens=draft_tokens,
        )
        args.update(schedule)
        # The tuple verify's per-request scratch, as memory_pool prices it.
        with (
            rc.get_context().override_server_args(**args),
            patch(
                "sglang.srt.mem_cache.kv_cache_configurator.spec_intermediate_bytes_per_req",
                return_value=tuple_bytes_per_req,
            ),
            patch(
                "sglang.srt.mem_cache.kv_cache_configurator.pp_spec_stable_rows_enabled",
                return_value=pp_spec,
            ),
        ):
            remaining = KVCacheConfigurator._handle_max_mamba_cache(
                fake, total_mib / 1024
            )
            return get_schedule().max_mamba_cache_size, remaining * (1 << 30)

    def test_auto_capacity_reserves_backend_state(self):
        self.assertEqual(self._size(0), (9, 80 << 20))
        self.assertEqual(self._size(4 << 20), (4, 80 << 20))

    def test_request_row_state_is_charged_once_per_request_row(self):
        # live requests, the padding row and a PD decode's 3 pre-allocated rows
        mib = 1 << 20
        for dp_size in (1, 2):
            with self.subTest(dp=dp_size):
                rows = 8 // dp_size + 1 + 3
                slots, remaining = self._size(
                    0, row_bytes=mib, dp_size=dp_size, max_running_requests=8
                )
                self.assertEqual(slots, (40 - rows - 4) // 4)
                self.assertEqual(remaining, (120 - rows - 4 * (slots + 1)) * mib)

    def test_fixed_capacity_charges_padding_and_partitioned_state(self):
        for pp_size in (1, 2):
            for dp_size in (1, 2):
                for schedule in (
                    dict(max_mamba_cache_size=8),
                    dict(disable_radix_cache=True, max_running_requests=8),
                ):
                    with self.subTest(pp=pp_size, dp=dp_size, **schedule):
                        slots, remaining = self._size(
                            8 << 20, pp_size=pp_size, dp_size=dp_size, **schedule
                        )
                        self.assertEqual(slots, 8 // dp_size)
                        self.assertEqual(
                            remaining,
                            (120 << 20) - (slots + 1) * (12 << 20) // pp_size,
                        )

    def test_post_capture_reserves_slots_and_charges_only_fixed_state(self):
        """Sized after capture: the pool reserves VA for every slot the budget
        could hold and charges nothing for it now; fixed request-row state and
        the speculative scratch for the running requests are still allocated."""
        mib = 1 << 20
        self.assertEqual(self._size(0, post_capture=True), (29, 120 * mib))
        self.assertEqual(self._size(4 * mib, post_capture=True), (14, 120 * mib))
        self.assertEqual(
            self._size(0, row_bytes=mib, max_running_requests=8, post_capture=True),
            (26, 108 * mib),
        )
        # 4 running requests + the padding row, 2 draft snapshots of 4 MiB each.
        self.assertEqual(
            self._size(0, draft_tokens=2, max_running_requests=4, post_capture=True),
            (29, 80 * mib),
        )

    def test_speculative_auto_capacity_keeps_scratch_separate(self):
        # The mock's 3 pre-allocation scratch rows are guarded (upstream
        # #44015): with neither the ReplaySSM-spec conjunction nor PP-spec
        # stable rows on, the pools do not allocate them and the budget must
        # not charge them. K=3 from the joint solve (40 MiB budget, 4 MiB per
        # req, D=2, ratio=2); 120 - 4*(1+1)*2 - 4*(3+1) = 120 - 16 - 16 = 88.
        self.assertEqual(self._size(0, draft_tokens=2), (3, 88 << 20))
        # 4 MiB extra per slot: K=2, 120 - 4*(1+1)*2 - (4+4)*(2+1)
        # = 120 - 16 - 24 = 80 MiB.
        self.assertEqual(self._size(4 << 20, draft_tokens=2), (2, 80 << 20))

    def test_tuple_verify_auto_capacity_never_shrinks_slots_or_kv(self):
        """The auto solve prices each running request's scratch as per-draft
        snapshots. The tuple verify spends the difference on slots only while
        they cap the running requests, and leaves the rest to the KV cache.
        With the #44015 guard off (the default) every intermediate row count
        (charge and freed difference alike) excludes the mock's pre-allocation
        rows, so the freed bytes can never overspend the solved budget."""
        # Snapshot arm: solve K=3, 1 capped req + 1 padding row of 2 x 4 MiB
        # scratch = 16 MiB; 120 - 16 - (3+1)*4 = 88 MiB.
        self.assertEqual(self._size(0, draft_tokens=2), (3, 88 << 20))
        # The freed 2 x 7 MiB lifts the cap to 2 running reqs (1 more slot
        # and tuple rows); K=4, 3 tuple rows of 1 MiB, (4+1)*4 main:
        # 120 - 3 - 20 = 97 MiB to KV (mamba uses 23 <= the 40 MiB budget).
        self.assertEqual(
            self._size(0, draft_tokens=2, tuple_bytes_per_req=1 << 20),
            (4, 97 << 20),
        )
        # Already at max_running_requests: every freed byte goes to KV.
        # K stays 3; 2 tuple rows of 1 MiB: 120 - 2 - (3+1)*4 = 102 MiB.
        self.assertEqual(
            self._size(
                0,
                draft_tokens=2,
                tuple_bytes_per_req=1 << 20,
                max_running_requests=1,
            ),
            (3, 102 << 20),
        )

    def test_tuple_verify_fixed_capacity_frees_scratch_for_kv(self):
        """With the slots fixed, the tuple verify only shrinks each request's
        scratch row, and the difference goes to the KV cache. With the
        #44015 guard off the mock's pre-allocation rows are neither
        allocated nor charged: 4 capped + 1 = 5 rows and 8 K + 1 = 9 rows."""
        for schedule, scratch_rows in (
            (dict(max_mamba_cache_size=8), 5),
            (dict(disable_radix_cache=True, max_running_requests=8), 9),
        ):
            with self.subTest(**schedule):
                slots, kv = self._size(0, draft_tokens=2, **schedule)
                tuple_slots, tuple_kv = self._size(
                    0, draft_tokens=2, tuple_bytes_per_req=1 << 20, **schedule
                )
                self.assertEqual(tuple_slots, slots)
                # Each row drops 2 x 4 MiB of snapshots for 1 MiB of tuples.
                self.assertEqual(tuple_kv - kv, scratch_rows * (7 << 20))

    def test_pd_prefill_does_not_reserve_speculative_scratch(self):
        """A PD prefill server's hybrid req pool never allocates the per-draft-token
        verify snapshots, so none of the three capacity branches may charge them."""
        prefill = dict(disaggregation_mode="prefill")
        # Fixed capacity: 8 slots, ratio 2 -> 4 capped reqs; with the guard
        # off the scratch is (4 + 1) * 2 * 4 MiB = 40 MiB;
        # 120 - 40 - (8+1)*4 = 44 MiB. The scratch is only charged outside
        # PD prefill.
        self.assertEqual(
            self._size(0, draft_tokens=2, max_mamba_cache_size=8), (8, 44 << 20)
        )
        self.assertEqual(
            self._size(0, draft_tokens=2, max_mamba_cache_size=8, **prefill),
            (8, 84 << 20),
        )
        # Capacity from max_running_requests with the radix cache disabled.
        # The branch solves K to 8, so the scratch spans (8 + 1) rows:
        # 120 - 4*(8+1)*2 - (8+1)*4 = 120 - 72 - 36 = 12 MiB (the synthetic
        # fixture just pins the arithmetic; a real launch would refuse).
        fixed = dict(disable_radix_cache=True, max_running_requests=8)
        self.assertEqual(self._size(0, draft_tokens=2, **fixed), (8, 12 << 20))
        self.assertEqual(
            self._size(0, draft_tokens=2, **fixed, **prefill), (8, 84 << 20)
        )
        # Auto capacity sizes like a non-speculative server.
        self.assertEqual(self._size(0, draft_tokens=2, **prefill), self._size(0))
        # Prefill pools that still allocate the snapshots keep the reserve,
        # with the guard-off row count (capped + padding):
        # 120 - 4*(4+1)*2 - (8+1)*4 = 120 - 40 - 36 = 44 MiB. Under
        # role-switch the decode-shape raise adds (4+3)*1 rows, below the
        # explicit K of 8, so main slots stay charged at 8.
        for allocates in (
            dict(enable_pd_role_switch=True),
            dict(enable_unified_memory=True),
        ):
            with self.subTest(**allocates):
                self.assertEqual(
                    self._size(
                        0,
                        draft_tokens=2,
                        max_mamba_cache_size=8,
                        **prefill,
                        **allocates,
                    ),
                    (8, 44 << 20),
                )

    def test_pp_spec_guard_charges_scratch_rows_inside_budget(self):
        # PP-spec stable rows make the pools allocate the mock's 3
        # pre-allocation scratch rows; the guarded charge and the solve's
        # budget deduction keep mamba inside its share. 720 MiB total ->
        # 240 MiB budget; solve K0=(240-24-12)//8=25 (24 = 3 rows * 4 MiB * D
        # priced in first); capped 12, freed (12+3+1)*7=112 -> extra 12 ->
        # K=48; 24+3+1=28 tuple rows of 1 MiB, (48+1)*4 main:
        # 720 - 28 - 196 = 496 MiB.
        on_slots, on_kv = self._size(
            0,
            draft_tokens=2,
            tuple_bytes_per_req=1 << 20,
            pp_spec=True,
            total_mib=720,
        )
        self.assertEqual((on_slots, on_kv), (48, 496 << 20))
        # Guard off on the same shape: K0=(240-12)//8=28, freed (14+1)*7=105
        # -> extra 11 -> K=50; 25+1=26 rows, (50+1)*4 main:
        # 720 - 26 - 204 = 490 MiB.
        off_slots, off_kv = self._size(
            0, draft_tokens=2, tuple_bytes_per_req=1 << 20, total_mib=720
        )
        self.assertEqual((off_slots, off_kv), (50, 490 << 20))
        # Regression pin for the overspend (review Finding 2): what the pools
        # actually allocate must never exceed the mamba budget, in either arm.
        mib = 1 << 20
        for slots, kv in ((on_slots, on_kv), (off_slots, off_kv)):
            rows = (min(slots // 2, 256) + (3 if slots == on_slots else 0) + 1) * mib
            self.assertLessEqual((slots + 1) * 4 * mib + rows, 240 * mib)

    def test_replayssm_conjunction_skips_scratch_reserve(self):
        # The guard mirrors the pool's ReplaySSM conjunction, and replayssm
        # also drops the intermediate reserve entirely (the pool keeps no
        # per-step scratch), so K and KV match a non-speculative server.
        self.assertEqual(
            self._size(0, draft_tokens=2, gdn=True, enable_linear_replayssm_spec=True),
            (9, 80 << 20),
        )

    def test_main_slot_raise_ignores_scratch_guard(self):
        # #44015 left the decode pool's MAIN raise unconditional, so the
        # main-slot charge follows decode_pre_alloc_size, not the scratch
        # guard: switching PP-spec must not move a decode launch. K=4,
        # capped 2 -> the raise takes max(4, (2+3)*1) = 5 slots:
        # 120 - (5+1)*4 = 96 MiB, in both arms.
        off = self._size(
            0,
            disaggregation_mode="decode",
            max_mamba_cache_size=4,
        )
        on = self._size(
            0,
            disaggregation_mode="decode",
            max_mamba_cache_size=4,
            pp_spec=True,
        )
        self.assertEqual(on, off)
        self.assertEqual(off, (4, 96 << 20))


class TestHostOnlyEmptyTrackingSlot(CustomTestCase):
    """A running request's host-only checkpoint takes the empty-slot decision of
    the device read from the request's host flag, without a sync."""

    @staticmethod
    def _prepare(buffer, empty, keep_idx):
        comp = object.__new__(MambaComponent)
        comp.host_only_checkpoint = True
        comp.checkpoints_level = 3
        comp.cache = SimpleNamespace(
            enable_mamba_extra_buffer=True,
            is_swa_enabled=False,
            req_to_token_pool=SimpleNamespace(
                get_mamba_ping_pong_keep_idx=lambda req: req.kv.mamba_last_track_idx
            ),
        )
        req = SimpleNamespace(
            bidir_prefix_len=-1,
            kv=SimpleNamespace(
                mamba_last_track_seqlen=64,
                mamba_last_track_idx=keep_idx,
                mamba_ping_pong_track_buffer=buffer,
                mamba_ping_pong_empty=empty,
            ),
        )
        params = InsertParams()
        cache_len = comp.prepare_for_caching_req(
            req, params, token_ids_len=100, is_finished=False
        )
        return cache_len, params

    def test_empty_slot_decision_needs_no_device_read(self):
        cuda = torch.cuda.is_available()
        buffer = torch.tensor([5, -1], device="cuda" if cuda else "cpu")
        for keep_idx, empty in ((0, False), (1, True)):
            with self.subTest(keep_idx=keep_idx):
                # The device read the host flag replaces.
                self.assertEqual(int(buffer[keep_idx].item()) < 0, empty)
                if cuda:
                    torch.cuda.set_sync_debug_mode("error")
                try:
                    with patch.object(
                        torch.Tensor, "item", side_effect=AssertionError("read")
                    ):
                        cache_len, params = self._prepare(
                            buffer, [False, True], keep_idx
                        )
                finally:
                    if cuda:
                        torch.cuda.set_sync_debug_mode(0)
                self.assertEqual(cache_len, 0 if empty else 64)
                if empty:
                    self.assertIsNone(params.mamba_host_src)
                else:
                    self.assertEqual(params.mamba_host_src.tolist(), [5])


class _FakeCopyEvent:
    def __init__(self):
        self.synchronize = Mock()


def _host_only_component(*, enable_storage=False, linker=None, kv_storage=True):
    """A MambaComponent whose HiCache D2H copy and state storage are recorded, not run."""
    with patch(
        "sglang.test.kits.unified_radix_cache.fixtures.get_device",
        return_value="cpu",
    ):
        cache, _, _ = build_fixture(
            TestMambaDonationCheckpointIntegration.cfg, mamba_cache_chunk_size=4
        )
    comp = cache.components[ComponentType.MAMBA]
    done = _FakeCopyEvent()
    engine = SimpleNamespace(
        device_to_host_stream=SimpleNamespace(wait_event=Mock()),
        host_to_device_stream=SimpleNamespace(wait_event=Mock()),
        submit_device_to_host=Mock(return_value=SimpleNamespace(finish_event=done)),
    )
    forward_stream = SimpleNamespace(wait_event=Mock())
    controller = SimpleNamespace(
        l2_transfer_engine=engine,
        load_fence_stream=forward_stream,
        write_fence_stream=forward_stream,
        forward_on_fence_stream=True,
        _move_write_operation=lambda op: (None, None, op.pool_transfers),
        _l2_transfers=lambda host, device, pools: pools,
        enable_storage=enable_storage,
        kv_storage=SimpleNamespace(record_host_transfer=Mock()) if kv_storage else None,
    )
    cache.cache_controller = controller
    cache.linker = linker
    cache.enable_storage = enable_storage
    comp._mamba_pool_host = SimpleNamespace(alloc=lambda n: torch.tensor([7]))
    storage = SimpleNamespace(free_state_slots=Mock())
    comp._state = lambda: (storage, "state")
    return comp, controller, engine, done, storage


class TestHostOnlyParkedCheckpointCopy(CustomTestCase):
    def _copy(self, comp, *, finished, keep_idx):
        params = InsertParams()
        comp._stash_host_checkpoint_source(
            params, torch.tensor([3]), is_finished=finished, keep_idx=keep_idx
        )
        comp._copy_mamba_slot_to_host(params, params.mamba_host_src)
        return params

    def test_only_a_freed_unparked_source_waits_on_the_host(self):
        for finished, keep_idx, host_wait, parked in (
            (False, None, False, False),  # a running request keeps the slot
            (True, None, True, False),  # the request slot is freed next
            (True, 1, False, True),  # the tracking slot is parked instead
        ):
            comp, _, engine, done, _ = _host_only_component()
            with self.subTest(finished=finished, keep_idx=keep_idx):
                params = self._copy(comp, finished=finished, keep_idx=keep_idx)
                self.assertEqual(done.synchronize.called, host_wait)
                self.assertIs(params.mamba_host_parked, parked)
                self.assertEqual(len(comp._parked), int(parked))
                self.assertEqual(
                    engine.host_to_device_stream.wait_event.called, not host_wait
                )

    def test_the_copy_is_recorded_for_page_moves_and_adds_no_wait(self):
        """A unified pool's page move waits only for recorded transfers; unrecorded,
        a relief can reuse a parked or running slot's bytes before the copy reads.
        Recording adds no wait: the host waits only as it did without a storage."""
        for finished, keep_idx, host_wait in (
            (False, None, False),
            (True, None, True),
            (True, 1, False),
        ):
            for kv_storage in (True, False):
                comp, controller, engine, done, _ = _host_only_component(
                    kv_storage=kv_storage
                )
                with self.subTest(finished=finished, keep_idx=keep_idx, kv=kv_storage):
                    self._copy(comp, finished=finished, keep_idx=keep_idx)
                    self.assertEqual(done.synchronize.called, host_wait)
                    if kv_storage:
                        record = controller.kv_storage.record_host_transfer
                        record.assert_called_once_with(
                            done,
                            engine.submit_device_to_host.call_args.args[0],
                            writes=False,
                        )

    def test_l3_storage_or_a_linker_waits_for_the_copy_before_publishing(self):
        # Their CPU threads read and write host slots outside the waiting streams;
        # the host waits anyway, so a finished request's tracking slot is not parked.
        for l3 in (dict(enable_storage=True), dict(linker=object())):
            for finished, keep_idx in ((False, None), (True, 1)):
                comp, _, _, done, _ = _host_only_component(**l3)
                with self.subTest(l3=l3, finished=finished):
                    params = self._copy(comp, finished=finished, keep_idx=keep_idx)
                    done.synchronize.assert_called_once()
                    self.assertFalse(params.mamba_host_parked)
                    self.assertEqual(comp.parked_slot_count(), 0)

    def test_the_host_waits_where_write_backs_cannot_fence_on_streams(self):
        """The write-back fence's gate: under PD decode, a buffer pipeline, unified
        memory or a load fence off the forward stream, stream waits miss a reader."""
        from sglang.srt import runtime_context as rc

        for case in ("pd_decode", "buffer_pipeline", "unified_memory", "load_fence"):
            for finished, keep_idx in ((False, None), (True, 1)):
                comp, controller, _, done, _ = _host_only_component()
                with self.subTest(case=case, finished=finished), ExitStack() as stack:
                    if case == "pd_decode":
                        stack.enter_context(
                            rc.get_disagg().override(disaggregation_mode="decode")
                        )
                    elif case == "unified_memory":
                        stack.enter_context(
                            rc.get_memory().override(enable_unified_memory=True)
                        )
                    elif case == "buffer_pipeline":
                        comp.cache.buffer_pipeline = object()
                    else:
                        controller.load_fence_stream = SimpleNamespace()
                    params = self._copy(comp, finished=finished, keep_idx=keep_idx)
                    done.synchronize.assert_called_once()
                    self.assertFalse(params.mamba_host_parked)
                    self.assertEqual(comp.parked_slot_count(), 0)

    def test_without_overlap_a_running_request_orders_the_current_stream(self):
        """Without overlap the next forward writes a kept slot on the current stream,
        so it waits on the copy too; a parked slot waits on the host at its reap."""
        from sglang.srt.mem_cache import unified_radix_cache

        for overlap in (True, False):
            for finished, keep_idx, slot_waits in (
                (False, None, True),  # the next forward writes the kept slot
                (True, 1, False),  # parked: no stream writes it before its reap
            ):
                comp, controller, engine, done, _ = _host_only_component()
                controller.forward_on_fence_stream = overlap
                current = SimpleNamespace(wait_event=Mock())
                with (
                    self.subTest(overlap=overlap, finished=finished),
                    patch.object(
                        unified_radix_cache.device_module,
                        "current_stream",
                        return_value=current,
                    ),
                ):
                    self._copy(comp, finished=finished, keep_idx=keep_idx)
                    done.synchronize.assert_not_called()
                    engine.host_to_device_stream.wait_event.assert_called_once_with(
                        done
                    )
                    self.assertEqual(
                        controller.write_fence_stream.wait_event.call_args_list,
                        [call(done)] if slot_waits else [],
                    )
                    self.assertEqual(
                        current.wait_event.call_args_list,
                        [call(done)] if slot_waits and not overlap else [],
                    )

    def test_an_unused_host_value_waits_for_its_copy_before_it_is_freed(self):
        comp, _, _, done, _ = _host_only_component()
        params = self._copy(comp, finished=False, keep_idx=None)
        done.synchronize.assert_not_called()
        freed = []
        comp.free_host_values = lambda values: freed.append(
            (done.synchronize.call_count, values)
        )
        comp._release_unused_host_checkpoint(
            InsertResult(prefix_len=0, mamba_exist=True), params
        )
        self.assertEqual(freed, [(1, [params.mamba_host_value])])

    def test_parked_slots_are_freed_two_steps_later_or_on_demand(self):
        comp, _, _, done, storage = _host_only_component()
        self._copy(comp, finished=True, keep_idx=0)
        comp.reap_parked_slots()
        storage.free_state_slots.assert_not_called()
        comp.reap_parked_slots()
        done.synchronize.assert_called_once()
        self.assertEqual(comp.parked_slot_count(), 0)
        self._copy(comp, finished=True, keep_idx=0)
        comp.reap_parked_slots(force=True)
        self.assertEqual(storage.free_state_slots.call_count, 2)

    def test_cleanup_leaves_a_parked_tracking_slot_to_the_reaper(self):
        """Whether or not the insert stored the checkpoint, the request's release must
        keep its parked tracking slot; freeing it there too hands it out twice."""
        for mamba_exist in (False, True):
            comp, _, _, _, storage = _host_only_component()
            comp.host_only_checkpoint = True
            comp.cache.enable_mamba_extra_buffer = True
            comp.free_host_values = Mock()
            storage.quantizes_checkpoints = lambda sub_pool: False
            storage.release_state = Mock()
            # A tracked checkpoint: cleanup's untracked-state assert does not apply.
            req = SimpleNamespace(kv=SimpleNamespace(mamba_last_track_seqlen=4))
            with self.subTest(mamba_exist=mamba_exist):
                params = self._copy(comp, finished=True, keep_idx=1)
                comp.cleanup_after_caching_req(
                    req,
                    is_finished=True,
                    insert_result=InsertResult(prefix_len=0, mamba_exist=mamba_exist),
                    insert_params=params,
                )
                storage.release_state.assert_called_once_with("state", req, keep=1)
                storage.free_state_slots.assert_not_called()
                comp.reap_parked_slots(force=True)
                storage.free_state_slots.assert_called_once()
                self.assertEqual(
                    storage.free_state_slots.call_args.args[1].tolist(), [3]
                )

    def test_a_cache_flush_returns_parked_slots_before_the_pool_clear(self):
        """A flush resets the cache and then clears the pools; a slot still parked
        across the clear is freed twice, and two requests get it."""
        with patch(
            "sglang.test.kits.unified_radix_cache.fixtures.get_device",
            return_value="cpu",
        ):
            cache, _, pool = build_fixture(
                TestMambaDonationCheckpointIntegration.cfg, mamba_cache_chunk_size=4
            )
        comp = cache.components[ComponentType.MAMBA]
        comp.host_only_checkpoint = True
        cache.cache_controller = Mock(enable_storage=False)
        comp._parked.append((0, pool.mamba_allocator.alloc(1), _FakeCopyEvent()))
        cache.reset()
        self.assertEqual(cache.mamba_protected_size(), 0)
        pool.clear()
        comp.reap_parked_slots(force=True)
        free = pool.mamba_allocator.free_slots.tolist()
        self.assertEqual(sorted(free), list(range(1, pool.mamba_allocator.size + 1)))


class TestBidirMambaCacheBoundaries(CustomTestCase):
    def test_state_only_and_no_buffer_and_checkpoint_and_decode_guards(self):
        import sys
        import types

        from sglang.srt.managers.schedule_batch import ScheduleBatch
        from sglang.srt.mem_cache.decode_tracking import (
            plan_verify_tracking,
            settle_decode_tracking,
            verify_can_cross_boundary,
        )
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
        from sglang.srt.runtime_context import get_context

        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)

        # State-only prefill with synthetic output token keeps exact 80-token state.
        copied = []
        component = object.__new__(MambaComponent)
        component.tree_core = SimpleNamespace(page_size=1)
        component.cache = SimpleNamespace(
            enable_mamba_extra_buffer=True,
            req_to_token_pool=SimpleNamespace(
                get_mamba_ping_pong_keep_idx=lambda _r: 1
            ),
        )
        component._state = lambda: (
            SimpleNamespace(copy_state=lambda **kw: copied.append(kw)),
            "mamba",
        )
        req_state = Req(
            rid="state80",
            origin_input_text="",
            origin_input_ids=array("q", range(80)),
            sampling_params=SamplingParams(max_new_tokens=0),
            bidir_prefix_len=80,
        )
        req_state.kv.set_row_len(80)
        req_state.output_ids.append(999)
        req_state.refresh_fill_ids()
        req_state.kv.mamba_last_track_seqlen = 64
        req_state.kv.mamba_pool_idx = torch.tensor(3, dtype=torch.int64)
        req_state.kv.mamba_ping_pong_track_buffer = torch.tensor(
            [1, 2], dtype=torch.int64
        )
        component._track_state_only_end(req=req_state, token_ids_len=80)
        self.assertEqual(len(copied), 1)
        self.assertEqual(req_state.kv.mamba_last_track_seqlen, 80)

        # State+question prefill must skip state-only copy and no_buffer donate.
        req_sq = Req(
            rid="sq120",
            origin_input_text="",
            origin_input_ids=array("q", range(120)),
            sampling_params=SamplingParams(max_new_tokens=0),
            bidir_prefix_len=80,
        )
        req_sq.kv.set_row_len(120)
        req_sq.kv.mamba_last_track_seqlen = 64
        req_sq.kv.mamba_pool_idx = torch.tensor(4, dtype=torch.int64)
        req_sq.kv.mamba_ping_pong_track_buffer = torch.tensor([5, 6], dtype=torch.int64)
        component._track_state_only_end(req=req_sq, token_ids_len=80)
        self.assertEqual(len(copied), 1)

        component.cache.enable_mamba_extra_buffer = False
        component.host_only_checkpoint = False
        component._state = lambda: (
            SimpleNamespace(
                settle_replay=lambda *_a, **_kw: 0,
                quantizes_checkpoints=lambda _s: False,
            ),
            "mamba",
        )
        self.assertEqual(
            component.prepare_for_caching_req(
                req=req_sq,
                insert_params=InsertParams(),
                token_ids_len=80,
                is_finished=True,
            ),
            0,
        )
        self.assertEqual(
            component.prepare_for_caching_req(
                req=req_state,
                insert_params=InsertParams(),
                token_ids_len=80,
                is_finished=True,
            ),
            80,
        )

        # Unfinished checkpoint returns 0 if tracked depth exceeds token_ids_len.
        component.cache.enable_mamba_extra_buffer = True
        req_over = SimpleNamespace(
            bidir_prefix_len=80,
            kv=SimpleNamespace(mamba_last_track_seqlen=128),
        )
        self.assertEqual(
            component.prepare_for_caching_req(
                req=req_over,
                insert_params=InsertParams(),
                token_ids_len=80,
                is_finished=False,
            ),
            0,
        )

        # UnifiedRadixCache caps up_to at bidir_prefix_len and skips fallback on causal.
        seen_lens = []
        fallback_calls = []

        class _CaptureComp:
            def prepare_for_caching_req(self, *, token_ids_len, **_kw):
                seen_lens.append(token_ids_len)
                return 0

            def floor_cache_len(self, n):
                return n

            def free_out_of_window_slots(self, *_a):
                return None

            def cleanup_after_caching_req(self, *_a, **_kw):
                return None

        ucache = UnifiedRadixCache.__new__(UnifiedRadixCache)
        ucache.disable = False
        ucache.req_to_token_pool = SimpleNamespace(
            req_to_token=torch.arange(16, dtype=torch.int64).unsqueeze(0)
        )
        ucache._components_tuple = (_CaptureComp(),)
        ucache.tree_core = SimpleNamespace(is_eagle=False)
        ucache._bidir_state_block_fallback = lambda **kw: (
            fallback_calls.append(kw) or (0, kw["insert_params"])
        )
        req_sq.kv.req_pool_idx = 0
        req_sq.full_untruncated_fill_ids = array("q", range(120))
        ucache._checkpoint_into_tree(req=req_sq, up_to=120)
        self.assertEqual(seen_lens[-1], 80)
        self.assertEqual(len(fallback_calls), 1)

        req_causal = Req(
            rid="causal",
            origin_input_text="",
            origin_input_ids=array("q", range(12)),
            sampling_params=SamplingParams(),
            bidir_prefix_len=-1,
        )
        req_causal.kv.req_pool_idx = 0
        req_causal.full_untruncated_fill_ids = array("q", range(12))
        ucache._checkpoint_into_tree(req=req_causal, up_to=12)
        self.assertEqual(len(fallback_calls), 1)

        # LMCacheUnifiedRadixCache.checkpoint caps up_to at bidir_prefix_len.
        fake_meta = types.ModuleType("lmcache.integration.sglang.lmcache_mp_metadata")
        fake_meta.LMCacheExternalFlow = object
        fake_meta.LMCachePendingStore = object
        fake_conn = types.ModuleType(
            "lmcache.integration.sglang.unified_lmcache_mp_connector"
        )
        fake_conn.UnifiedLMCacheMPConnector = object
        fake_modules = {
            "lmcache": types.ModuleType("lmcache"),
            "lmcache.integration": types.ModuleType("lmcache.integration"),
            "lmcache.integration.sglang": types.ModuleType(
                "lmcache.integration.sglang"
            ),
            "lmcache.integration.sglang.lmcache_mp_metadata": fake_meta,
            "lmcache.integration.sglang.unified_lmcache_mp_connector": fake_conn,
        }
        lm_seen = []
        with patch.dict(sys.modules, fake_modules):
            from sglang.srt.mem_cache.storage.lmcache.lmcache_unified_radix_cache import (
                LMCacheUnifiedRadixCache,
            )

            lm_cache = LMCacheUnifiedRadixCache.__new__(LMCacheUnifiedRadixCache)
            lm_cache._publish_external_loaded_prefix = lambda _r, token_ids_len: (
                lm_seen.append(token_ids_len)
            )
            lm_cache._retire_loaded_flow = lambda _rid: None
            lm_cache._submit_store = lambda _r, toks: lm_seen.append(len(toks))
            lm_cache._request_session_finish = lambda _rid: None
            with patch.object(
                UnifiedRadixCache,
                "checkpoint",
                lambda _s, _r, up_to: lm_seen.append(up_to),
            ):
                lm_cache.checkpoint(req=req_sq, up_to=120)
        self.assertEqual(lm_seen, [80, 80, 80])

        # Decode Mamba tracking is suppressed for bidir requests.
        req_sq.kv.set_row_len(126)
        lazy_sb = ScheduleBatch(reqs=[req_sq])
        lazy_sb.token_to_kv_pool_allocator = SimpleNamespace(
            storage=None, state=SimpleNamespace(tracks_decode_state=True)
        )
        lazy_sb.decode_tracking = plan_verify_tracking(
            lazy_sb, mamba_track_interval=64, max_span=4
        )
        self.assertEqual(lazy_sb.decode_tracking.positions, (-1,))
        req_causal.kv.set_row_len(126)
        self.assertTrue(
            verify_can_cross_boundary(
                req=req_causal, mamba_track_interval=64, max_span=4
            )
        )
        lazy_sb.spec_algorithm = SimpleNamespace(is_none=lambda: False)
        with patch("sglang.srt.mem_cache.decode_tracking._verify_boundary") as crossing:
            settle_decode_tracking(
                SimpleNamespace(page_size=1),
                req_sq,
                lazy_sb,
                0,
                verify=VerifyProgress(start=126, end=130, device_end=130),
            )
            crossing.assert_not_called()

        # Prefill Mamba track end caps at bidir_prefix_len.
        from sglang.srt.configs.mamba_utils import SnapshotGrid
        from sglang.srt.layers.attention.mamba.prefill_track_metadata import (
            encode_track_seqlen,
        )
        from sglang.srt.mem_cache.prefill_checkpoint import prepare_checkpoint

        pool = SimpleNamespace(get_mamba_ping_pong_other_idx=lambda idx: 1 - idx)
        req_pref = Req(
            rid="pref",
            origin_input_text="",
            origin_input_ids=array("q", range(140)),
            sampling_params=SamplingParams(),
            bidir_prefix_len=80,
        )
        req_pref.prefix_len = 0
        req_pref.extend_end = 140
        req_pref.kv.mamba_next_track_idx = 0
        with (
            patch(
                "sglang.srt.mem_cache.prefill_checkpoint.mamba_cache_chunk_size",
                return_value=64,
            ),
            patch(
                "sglang.srt.mem_cache.prefill_checkpoint.mamba_checkpoint_grid",
                return_value=64,
            ),
            patch(
                "sglang.srt.mem_cache.prefill_checkpoint.kv_storage_of",
                return_value=SimpleNamespace(advance=lambda *_a, **_kw: None),
            ),
        ):
            entry = prepare_checkpoint(
                req_pref,
                tree_page=1,
                snapshots=SnapshotGrid(64),
                pool=pool,
                allocator=SimpleNamespace(),
            )
        self.assertEqual(entry.depth, 64)
        self.assertEqual(
            encode_track_seqlen(entry, req_pref, snapshots=SnapshotGrid(64)),
            65,
        )

        # Decode prepare_for_decode clears track masks on bidir requests only.
        dec_bidir = Req(
            rid="dec-b",
            origin_input_text="",
            origin_input_ids=array("q", range(63)),
            sampling_params=SamplingParams(),
            bidir_prefix_len=40,
        )
        dec_causal = Req(
            rid="dec-c",
            origin_input_text="",
            origin_input_ids=array("q", range(63)),
            sampling_params=SamplingParams(),
            bidir_prefix_len=-1,
        )
        dec_bidir.kv.mamba_next_track_idx = 0
        dec_causal.kv.mamba_next_track_idx = 0
        dec_sb = ScheduleBatch.__new__(ScheduleBatch)
        dec_sb.reqs = [dec_bidir, dec_causal]
        dec_sb.has_bidir_reqs = True
        dec_sb.device = "cpu"
        dec_sb.model_config = SimpleNamespace(is_encoder_decoder=False)
        dec_sb.spec_algorithm = SimpleNamespace(is_none=lambda: True)
        dec_sb.hisparse_coordinator = None
        dec_sb.tree_cache = SimpleNamespace(page_size=1)
        dec_sb.req_pool_indices = torch.tensor([0, 1], dtype=torch.int64)
        dec_sb.req_to_token_pool = SimpleNamespace(
            req_index_to_mamba_ping_pong_track_buffer_mapping=torch.tensor(
                [[10, 11], [20, 21]], dtype=torch.int64
            )
        )
        dec_sb.out_cache_loc = torch.tensor([1, 2], dtype=torch.int64)
        dec_sb.beam_tail = None
        dec_sb.token_to_kv_pool_allocator = SimpleNamespace(page_size=1)
        with (
            patch(
                "sglang.srt.mem_cache.decode_tracking.get_exec",
                return_value=SimpleNamespace(
                    mamba=SimpleNamespace(
                        enable_mamba_extra_buffer=True,
                        enable_mamba_extra_buffer_lazy=False,
                        enable_mamba_decode_tracking=True,
                    )
                ),
            ),
            patch(
                "sglang.srt.mem_cache.decode_tracking.mamba_track_grid",
                return_value=64,
            ),
            patch(
                "sglang.srt.managers.schedule_batch.strip_beam_tail",
                lambda _b: None,
            ),
            patch(
                "sglang.srt.managers.schedule_batch.append_beam_tail",
                lambda _b: None,
            ),
            patch(
                "sglang.srt.managers.schedule_batch.alloc_for_decode",
                return_value=torch.tensor([1, 2], dtype=torch.int64),
            ),
            patch.object(torch.Tensor, "pin_memory", lambda self: self),
        ):
            for start_len, expected_mask in (
                (63, [False, True]),
                (62, [False, False]),
            ):
                dec_sb.seq_lens = torch.tensor(
                    [start_len, start_len], dtype=torch.int64
                )
                dec_sb.seq_lens_cpu = torch.tensor(
                    [start_len, start_len], dtype=torch.int64
                )
                dec_sb.orig_seq_lens = torch.tensor(
                    [start_len, start_len], dtype=torch.int64
                )
                dec_sb.prepare_for_decode()
                self.assertEqual(
                    dec_sb.decode_tracking.boundaries.mask, tuple(expected_mask)
                )


if __name__ == "__main__":
    unittest.main()
