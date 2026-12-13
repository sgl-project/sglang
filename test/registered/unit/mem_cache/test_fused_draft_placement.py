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
"""`place_fused_draft` and the target's fused-draft decision: which drafts
fuse into the host's entries, and where each runner's layers land.

Lifetimes determine shared or independent bands. Each runner owns disjoint
lanes; row geometry and dtype belong to its parts. DCP replicas and complete
host envelopes are priced in the same plan. Invalid layer declarations fail
before allocation.

    python -m pytest test/registered/unit/mem_cache/test_fused_draft_placement.py -v
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.mem_cache import kv_cache_configurator as kcc
from sglang.srt.mem_cache.kv.decl import (
    KV_PART,
    FullLifetime,
    MHAGeometry,
    StateLifetime,
    WindowLayers,
    WindowLifetime,
    kv_layer_decls,
    shared_lifetime,
    target_lifetimes,
)
from sglang.srt.mem_cache.kv.layout.unit import draft_owner, token_major
from sglang.srt.mem_cache.kv.plan import draft_parts, plan_kv_storage
from sglang.srt.mem_cache.layout.fused_draft import (
    LAYER_FULL,
    LAYER_STATE,
    LAYER_WINDOW,
    DenseDraftRegion,
    DraftKVGeometry,
    DraftKVProfile,
    DraftLayerSet,
    DraftStateGeometry,
    DraftStateRegion,
    FusedDraftDecision,
    FusedDraftPlacement,
    PlacementContext,
    RunnerLanes,
    draft_kv_profile,
    place_fused_draft,
)
from sglang.srt.runtime_context import get_parallel, override_platform
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

# The target's sub-pools; TARGET_WINDOW stands for its window sub-pool, named by the
# target window `_place` is given.
TARGET_WINDOW = object()
_HOSTS = ("full", TARGET_WINDOW)
_HOSTS_TRI = ("full", TARGET_WINDOW, "mamba")
_DTYPE = torch.bfloat16
# The default draft quant config of `_decide`: the one the host's dtype came from.
_LIKE_HOST = object()
_WINDOW = DraftKVGeometry(head_num=2, head_dim=64, v_head_dim=64)
_STATE = DraftStateGeometry(
    conv_state_shapes=((2, 4), (2, 4)),
    conv_dtype=torch.bfloat16,
    temporal_state_shape=(1, 8, 8),
    temporal_dtype=torch.float32,
)


def _profile(
    *,
    num_layers=1,
    window_layer_ids=(),
    num_depths=1,
    state_layer_ids=(),
    head_dim=64,
    v_head_dim=64,
    window=64,
):
    kinds = {}
    full_ids = tuple(i for i in range(num_layers) if i not in window_layer_ids)
    if full_ids:
        kinds[LAYER_FULL] = DraftLayerSet(
            layer_ids=full_ids,
            geometry=DraftKVGeometry(
                head_num=4, head_dim=head_dim, v_head_dim=v_head_dim
            ),
        )
    if window_layer_ids:
        kinds[LAYER_WINDOW] = DraftLayerSet(
            layer_ids=tuple(window_layer_ids), geometry=_WINDOW, window=window
        )
    if state_layer_ids:
        kinds[LAYER_STATE] = DraftLayerSet(
            layer_ids=tuple(state_layer_ids), geometry=_STATE
        )
    return DraftKVProfile(num_layers=num_layers, num_depths=num_depths, kinds=kinds)


def _place(profile, num_runners=1, host_names=_HOSTS, target_window=None):
    # Without a target window, TARGET_WINDOW names no sub-pool.
    lifetimes = {
        "full": FullLifetime(),
        "mamba": StateLifetime(),
        TARGET_WINDOW: (
            None if target_window is None else WindowLifetime(window=target_window)
        ),
    }
    return place_fused_draft(
        profile=profile,
        num_runners=num_runners,
        ctx=PlacementContext(
            target_lifetimes=tuple(
                lifetimes[h] for h in host_names if lifetimes[h] is not None
            )
        ),
        store_dtype=_DTYPE,
    )


class TestPlaceFusedDraft(CustomTestCase):
    def test_window_layers_ride_in_the_swa_sub_pool_within_the_target_window(self):
        # MiMoV2MTP shape: one window layer per runner, the target's own window.
        decision = _place(
            _profile(window_layer_ids=(0,), window=128),
            num_runners=3,
            target_window=128,
        )
        placement = decision.placement
        self.assertIsNotNone(placement, decision.declined)
        self.assertIsNone(decision.note)
        self.assertEqual(placement.hosts(), ("window_128",))
        self.assertIsNone(placement.region("full"))
        self.assertEqual(placement.region("window_128").lane_num, 3)
        self.assertEqual(placement.region("window_128").head_num, _WINDOW.head_num)
        for r in range(3):
            self.assertEqual(placement.lanes_for(r, "window_128"), range(r, r + 1))
            self.assertEqual(placement.lanes_for(r, "full"), range(0))

    def test_per_depth_head_places_each_depth_by_its_kind(self):
        # Inkling shape: depth 1 is a local (window) block, depths 0 and 2 full.
        decision = _place(
            _profile(num_layers=8, num_depths=8, window_layer_ids=(1,), window=64),
            num_runners=3,
            target_window=128,
        )
        placement = decision.placement
        self.assertIsNotNone(placement, decision.declined)
        self.assertEqual(placement.region("full").lane_num, 2)
        self.assertEqual(placement.region("window_64").lane_num, 1)
        self.assertEqual(placement.lanes_for(0, "full"), range(0, 1))
        self.assertEqual(placement.lanes_for(1, "window_64"), range(0, 1))
        self.assertEqual(placement.lanes_for(1, "full"), range(0))
        self.assertEqual(placement.lanes_for(2, "full"), range(1, 2))

    def test_inactive_depth_kinds_do_not_declare_storage(self):
        """Unused checkpoint depths cannot add a regionless window band."""
        from sglang.srt.mem_cache.kv.decl import MHAGeometry, kv_layer_decls
        from sglang.srt.mem_cache.kv.plan import plan_kv_storage

        placement = _place(
            _profile(num_layers=8, num_depths=8, window_layer_ids=(3,), window=64),
            num_runners=2,
            target_window=128,
        ).placement
        dense = MHAGeometry(
            head_num=1, head_dim=8, v_head_dim=8, kv_cache_dtype=torch.bfloat16
        )
        plan = plan_kv_storage(
            kv_layer_decls(
                full_layer_ids=(0,),
                full_geometry=dense,
                window_layer_ids=(1,),
                window_geometry=dense,
                window=128,
            ),
            page_size=4,
            fused_draft=placement,
        )
        self.assertEqual(placement.hosts(), ("full",))
        self.assertEqual(plan.draft_only_names(), frozenset())
        self.assertEqual({s.name for s in plan.sub_pools}, {"full", "window_128"})

    def test_unmatched_windows_get_independent_bands(self):
        # A window the target does not declare gets a band named by its own
        # length.
        for window, hosts, target_window, name in (
            (256, _HOSTS, 128, "window_256"),
            (64, _HOSTS, 128, "window_64"),
            (64, ("full", "mamba"), None, "window_64"),
        ):
            decision = _place(
                _profile(window_layer_ids=(0,), window=window),
                num_runners=2,
                target_window=target_window,
                host_names=hosts,
            )
            placement = decision.placement
            self.assertIsNotNone(placement, decision.declined)
            self.assertIsNone(placement.region("full"))
            self.assertEqual(placement.parts[name].lifetime.window, window)
            self.assertEqual(placement.region(name).lane_num, 2)
            self.assertEqual(placement.lanes_for(1, name), range(1, 2))

    def test_distinct_lifetimes_keep_different_geometries(self):
        decision = _place(
            _profile(num_layers=2, window_layer_ids=(1,), window=256),
            target_window=128,
        )
        self.assertIsNotNone(decision.placement, decision.declined)
        self.assertEqual(decision.placement.hosts(), ("full", "window_256"))
        self.assertNotEqual(
            decision.placement.region("full").head_num,
            decision.placement.region("window_256").head_num,
        )

    def test_per_depth_head_needs_one_runner_per_depth(self):
        self.assertIsNone(_place(_profile(num_layers=8, num_depths=8), 1).placement)
        self.assertIsNone(_place(_profile(num_layers=8, num_depths=8), 9).placement)

    def test_state_layers_ride_in_the_mamba_sub_pool(self):
        # Inkling shape: one block per depth, every depth carrying conv state.
        decision = _place(
            _profile(num_layers=8, num_depths=8, state_layer_ids=tuple(range(8))),
            num_runners=3,
            host_names=_HOSTS_TRI,
        )
        placement = decision.placement
        self.assertIsNotNone(placement, decision.declined)
        self.assertEqual(placement.hosts(), ("full", "mamba"))
        self.assertEqual(placement.region("mamba").lane_num, 3)
        self.assertEqual(placement.region("mamba").state, _STATE)
        # Three lanes have 96 bytes of conv payload; temporal rows begin at
        # the next 64-byte boundary, followed by three 256-byte state rows.
        self.assertEqual(placement.region("mamba").entry_bytes(), 128 + 3 * 256)
        for r in range(3):
            self.assertEqual(placement.lanes_for(r, "mamba"), range(r, r + 1))
        # A replicated head carries every state layer per runner.
        placement = _place(
            _profile(num_layers=2, state_layer_ids=(0, 1)),
            num_runners=2,
            host_names=_HOSTS_TRI,
        ).placement
        self.assertEqual(placement.region("mamba").lane_num, 4)
        self.assertEqual(placement.lanes_for(1, "mamba"), range(2, 4))

    def test_recurrent_draft_requires_a_target_checkpoint_policy(self):
        """Storage geometry cannot supply a missing recurrent checkpoint execution path."""
        decision = _place(_profile(state_layer_ids=(0,)), host_names=_HOSTS)
        self.assertIsNone(decision.placement)
        self.assertIn("checkpoint policy", decision.declined)
        with self.assertRaisesRegex(ValueError, "checkpoint policy"):
            kcc.KVCacheConfigurator._fused_draft_for_pool_factory(None, decision)

    def test_short_rows_reserve_padding_between_parts(self):
        """40 B K and V rows (4 heads of 5 BF16 values) each take 48 B."""
        placement = _place(_profile(head_dim=5, v_head_dim=5)).placement
        self.assertEqual(placement.region("full").entry_bytes(), 96)
        layout = token_major(
            draft_parts(placement, name="full", lifetime=FullLifetime()), page_size=1
        )
        k, v = (
            layout.rows(part=KV_PART, family=family, owner=draft_owner(0))
            for family in ("k", "v")
        )
        self.assertEqual((k.row_shape, v.row_shape), ((4, 5), (4, 5)))
        self.assertEqual((k.layer_offsets, v.layer_offsets), ((0,), (48,)))

    def test_asymmetric_rows_fuse_with_their_v_width(self):
        placement = _place(_profile(head_dim=64, v_head_dim=32)).placement
        self.assertIsNotNone(placement)
        self.assertEqual(placement.region("full").resolved_v_head_dim(), 32)
        self.assertEqual(placement.region("full").entry_bytes(), 4 * (64 + 32) * 2)

    def test_short_v_rows_have_their_own_padding(self):
        region = _place(_profile(head_dim=64, v_head_dim=5)).placement.region("full")
        self.assertEqual(region.entry_bytes(), 512 + 48)


def _config(**overrides):
    fields = dict(
        attention_arch=AttentionArch.MHA,
        is_hybrid_swa=True,
        is_compressed_kv_arch=False,
        swa_attention_layer_ids=[0],
        num_nextn_predict_layers=None,
        hf_text_config=SimpleNamespace(),
        get_num_kv_heads=lambda tp: max(1, 8 // tp),
        head_dim=64,
        v_head_dim=32,
        get_swa_num_kv_heads=lambda tp: max(1, 4 // tp),
        swa_head_dim=64,
        swa_v_head_dim=64,
        sliding_window_size=128,
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


_TRUNK_STATE = SimpleNamespace(
    mamba2_cache_params=SimpleNamespace(
        shape=SimpleNamespace(conv=((2, 4), (2, 4)), temporal=(1, 8, 8)),
        dtype=SimpleNamespace(conv=torch.bfloat16, temporal=torch.float32),
        layers=list(range(36)),
    )
)


class TestLifetimeSharing(CustomTestCase):
    """A draft layer shares the target sub-pool of equal retention, the rule the
    plan groups the target's own parts by."""

    def test_a_draft_state_shares_a_target_state_with_a_checkpoint_interval(self):
        target = StateLifetime(checkpoint_interval=64)
        self.assertIs(
            shared_lifetime((FullLifetime(), target), StateLifetime()), target
        )
        placement = place_fused_draft(
            profile=_profile(num_layers=2, state_layer_ids=(1,)),
            num_runners=1,
            ctx=PlacementContext(target_lifetimes=(FullLifetime(), target)),
            store_dtype=_DTYPE,
        ).placement
        self.assertEqual(placement.hosts(), ("full", "mamba"))
        self.assertEqual(placement.own_bands((FullLifetime(), target)), ())

    def test_a_draft_window_needs_a_positive_length(self):
        for window in (None, 0):
            with self.subTest(window=window), self.assertRaises(ValueError):
                shared_lifetime(
                    (FullLifetime(), WindowLifetime(window=None)),
                    WindowLifetime(window=window),
                )

    def test_the_plan_refuses_a_region_it_has_no_sub_pool_for(self):
        geometry = MHAGeometry(
            head_num=1, head_dim=8, v_head_dim=8, kv_cache_dtype=_DTYPE
        )
        decls = kv_layer_decls(
            full_layer_ids=(0,),
            full_geometry=geometry,
            windows=[WindowLayers(layer_ids=(1,), geometry=geometry, window=16)],
        )
        # A full layer shares the target's full sub-pool; a window of 64 gets a
        # band of its own.
        placement = place_fused_draft(
            profile=_profile(num_layers=2, window_layer_ids=(1,), window=64),
            num_runners=1,
            ctx=PlacementContext(target_lifetimes=target_lifetimes(decls)),
            store_dtype=_DTYPE,
        ).placement
        self.assertEqual(placement.hosts(), ("full", "window_64"))
        self.assertEqual(placement.own_bands(target_lifetimes(decls)), ("window_64",))
        plan_kv_storage(decls, page_size=4, fused_draft=placement)
        # A part the target's window retains, under a name the target's
        # sub-pool does not have, as a hand-built placement could name it.
        unknown = FusedDraftPlacement.from_counts(
            counts={"full": [1], "window_64": [1], "window_32": [1]},
            regions={**placement.regions, "window_32": placement.region("full")},
            lifetimes={"window_32": WindowLifetime(window=16)},
        )
        with self.assertRaisesRegex(ValueError, "window_32"):
            plan_kv_storage(decls, page_size=4, fused_draft=unknown)


class TestDraftKVProfile(CustomTestCase):
    def test_mla_window_routing_keeps_latent_geometry(self):
        """A routed window uses the draft's MLA row layout, just like FULL."""
        from sglang.srt.mem_cache.layout.fused_draft import (
            DraftMLAGeometry,
            MLADraftRegion,
        )

        config = _config(
            attention_arch=AttentionArch.MLA,
            kv_lora_rank=8,
            qk_rope_head_dim=8,
            hf_config=SimpleNamespace(architectures=["DeepseekV2ForCausalLM"]),
        )
        with patch("sglang.srt.configs.hybrid_arch.mambaish_config", return_value=None):
            profile = draft_kv_profile(config, num_layers=2, attn_tp_size=1, window=128)
        placement = _place(profile, target_window=16).placement
        for kind, host in ((LAYER_FULL, "full"), (LAYER_WINDOW, "window_128")):
            self.assertIsInstance(profile.kinds[kind].geometry, DraftMLAGeometry)
            self.assertIsInstance(placement.region(host), MLADraftRegion)

    def test_window_layers_require_a_retention_length(self):
        for window in (None, 0, -1):
            with (
                self.subTest(window=window),
                self.assertRaisesRegex(ValueError, "positive window"),
            ):
                _place(_profile(window_layer_ids=(0,), window=window))

    def test_heads_are_divided_by_attn_tp(self):
        with patch("sglang.srt.configs.hybrid_arch.mambaish_config", return_value=None):
            profile = draft_kv_profile(
                _config(), num_layers=2, attn_tp_size=2, window=128
            )
        self.assertEqual(profile.num_depths, 1)
        self.assertEqual(set(profile.kinds), {LAYER_FULL, LAYER_WINDOW})
        full = profile.kinds[LAYER_FULL]
        self.assertEqual(full.layer_ids, (1,))
        self.assertEqual(
            full.geometry, DraftKVGeometry(head_num=4, head_dim=64, v_head_dim=32)
        )
        window = profile.kinds[LAYER_WINDOW]
        self.assertEqual(window.layer_ids, (0,))
        self.assertEqual(
            window.geometry, DraftKVGeometry(head_num=2, head_dim=64, v_head_dim=64)
        )
        self.assertEqual(window.window, 128)

    def test_a_nextn_head_of_a_linear_attention_trunk_owns_no_state(self):
        """The head's config is the trunk's, so it is mamba-ish by class and
        lists the trunk's state layers, while the head is a full-attention
        block: profiling those layers would decline a draft that fuses."""
        config = _config(
            is_hybrid_swa=False, swa_attention_layer_ids=[], num_nextn_predict_layers=1
        )
        with patch(
            "sglang.srt.configs.hybrid_arch.mambaish_config", return_value=_TRUNK_STATE
        ):
            profile = draft_kv_profile(config, num_layers=1, attn_tp_size=1)
        self.assertEqual(set(profile.kinds), {LAYER_FULL})

    def test_a_per_depth_conv_chain_head_owns_one_state_block_per_depth(self):
        config = _config(
            swa_attention_layer_ids=[1],
            num_nextn_predict_layers=2,
            hf_text_config=SimpleNamespace(mtp_local_layer_ids=[1]),
        )
        with patch(
            "sglang.srt.configs.hybrid_arch.mambaish_config", return_value=_TRUNK_STATE
        ):
            profile = draft_kv_profile(config, num_layers=2, attn_tp_size=1)
        self.assertEqual(profile.num_depths, 2)
        self.assertEqual(profile.kinds[LAYER_FULL].layer_ids, (0,))
        self.assertEqual(profile.kinds[LAYER_WINDOW].layer_ids, (1,))
        state = profile.kinds[LAYER_STATE]
        self.assertEqual(state.layer_ids, (0, 1))
        self.assertEqual(state.geometry, _STATE)


class TestFusedDraftPlacement(CustomTestCase):
    def test_runner_ranges_must_tile_the_region(self):
        region = DenseDraftRegion(
            lane_num=2, head_num=1, head_dim=8, store_dtype=_DTYPE
        )
        tiled = FusedDraftPlacement.from_counts(
            counts={"full": [2]}, regions={"full": region}
        )
        with self.assertRaisesRegex(AssertionError, "must tile"):
            FusedDraftPlacement(
                runners=(RunnerLanes(ranges={"full": (0, 1)}),),
                parts=tiled.parts,
                regions=tiled.regions,
            )
        with self.assertRaisesRegex(AssertionError, "has draft lanes but no region"):
            FusedDraftPlacement(runners=(RunnerLanes(ranges={"full": (0, 1)}),))
        with self.assertRaisesRegex(AssertionError, "has layer counts but no region"):
            FusedDraftPlacement.from_counts(counts={"full": [1]}, regions={})


def _draft_geometry(sub_pool):
    """The geometry of the rows the fused draft's runner writes in a sub-pool."""
    return sub_pool.part(KV_PART, owner=draft_owner(0)).geometry


def _region_geometry(region):
    """A dense draft region's rows, as one lane of them."""
    return MHAGeometry(
        head_num=region.head_num,
        head_dim=region.head_dim,
        v_head_dim=region.resolved_v_head_dim(),
        kv_cache_dtype=region.resolved_kv_dtype(),
    )


def _fused_plan(cfg, placement, host):
    """``host`` in the plan the pool is built from, and the fused entry the
    configurator prices for it."""
    from sglang.srt.mem_cache.kv.plan import plan_kv_storage

    # A slotted dataclass: the decision is patched on the class.
    with patch.object(
        kcc.KVCacheConfigurator,
        "_fused_draft_decision",
        return_value=FusedDraftDecision(placement=placement),
    ):
        entry_bytes = cfg.planned_entry_bytes().get(host)
    plan = plan_kv_storage(
        cfg._kv_layer_decls(), page_size=cfg.page_size, fused_draft=placement
    )
    return plan.sub_pool(host), entry_bytes


class TestMambaHostPricing(CustomTestCase):
    """The mamba sub-pool's fused entry is priced from THIS runner's state
    layers, as the pool slices them; the whole model's list would also count
    other pipeline ranks'."""

    def test_a_mamba_region_prices_this_runners_state_layers(self):
        cfg = kcc.KVCacheConfigurator.__new__(kcc.KVCacheConfigurator)
        self.enterContext(published_topology(role="tokenizer", device="cpu"))
        cfg.sliding_window_size = None
        cfg.hybrid_gdn_config = None
        cfg.hybrid_kda_config = None
        self.enterContext(patch.object(kcc, "mamba_cache_chunk_size", return_value=64))
        cfg.is_hybrid_swa = False
        cfg.use_mla_backend = False
        cfg.kv_cache_dtype = _DTYPE
        cfg.kv_cache_dtype_str = None
        cfg.page_size = 1
        cfg.layer_info = SimpleNamespace(start_layer=2, end_layer=5)
        cfg.model_config = SimpleNamespace(
            get_num_kv_heads=lambda tp, dcp: 2, head_dim=8, v_head_dim=8
        )
        cfg.mambaish_config = SimpleNamespace(
            full_attention_layer_ids=[4],
            mamba2_cache_params=SimpleNamespace(
                layers=[0, 1, 2, 3],
                shape=SimpleNamespace(
                    conv=[(2, 2)], temporal=(2, 2), num_k_heads_per_tp=2
                ),
                dtype=SimpleNamespace(conv=_DTYPE, temporal=_DTYPE),
                is_kda=False,
            ),
        )
        state = DraftStateRegion(
            lane_num=1,
            state=DraftStateGeometry(
                conv_state_shapes=((2, 2),),
                conv_dtype=_DTYPE,
                temporal_state_shape=(2, 2),
                temporal_dtype=_DTYPE,
            ),
        )
        placement = FusedDraftPlacement.from_counts(
            counts={"mamba": [1]}, regions={"mamba": state}
        )
        with get_parallel().override(attn_tp_size=1, attn_dcp_size=1):
            sub_pool, entry_bytes = _fused_plan(cfg, placement, "mamba")
        self.assertEqual(len(sub_pool.layer_ids), 2)
        self.assertEqual(placement.region("mamba"), state)
        self.assertIs(sub_pool.spec.draft_region, placement.region("mamba"))
        # Two layers' state and the draft's block; all four layers would be more.
        self.assertEqual(entry_bytes, 160)


class TestUnifiedSWAHeadGeometry(CustomTestCase):
    """BUG REGRESSION. The hybrid-SWA factories hard-coded a symmetric shape
    on GPU hosts, so an asymmetric model (MiMo-V2-Flash, 192/128) allocated
    192-wide V rows in both sub-pools while the boot solve priced 128."""

    def _configurator(self):
        cfg = kcc.KVCacheConfigurator.__new__(kcc.KVCacheConfigurator)
        # The window the runner resolved for its layers.
        cfg.sliding_window_size = 128
        cfg.draft_parallel_layout = None
        cfg.is_hybrid_swa = True
        cfg.is_hybrid_swa_compress = False
        cfg.mambaish_config = None
        cfg.use_mla_backend = False
        cfg.kv_cache_dtype = _DTYPE
        cfg.kv_cache_dtype_str = None
        # Pages of 16 tokens, so a price of a whole page rather than of one
        # token's entry shows.
        cfg.page_size = 16
        cfg.layer_info = SimpleNamespace(
            start_layer=0,
            end_layer=4,
            full_attention_layer_ids=[0, 3],
            swa_attention_layer_ids=[1, 2],
        )
        cfg.model_config = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["MiMoV2FlashForCausalLM"]),
            sliding_window_size=128,
            get_num_kv_heads=lambda tp, dcp: 4,
            head_dim=192,
            v_head_dim=128,
            get_swa_num_kv_heads=lambda tp: 8,
            swa_head_dim=192,
            swa_v_head_dim=128,
            # The whole model's split; a runner prices its own layer_info.
            swa_attention_layer_ids=[1, 2, 4, 5],
        )
        return cfg

    def test_both_sub_pools_take_the_model_config_geometry(self):
        with get_parallel().override(attn_tp_size=1, attn_dcp_size=1):
            g = self._configurator()._unified_swa_head_geometry()
        self.assertEqual((g.head_num, g.head_dim, g.v_head_dim), (4, 192, 128))
        self.assertEqual(
            (g.swa_head_num, g.swa_head_dim, g.swa_v_head_dim), (8, 192, 128)
        )

    def test_the_fused_price_reads_the_same_geometry(self):
        region = DenseDraftRegion(
            lane_num=1, head_num=4, head_dim=64, store_dtype=_DTYPE
        )
        placement = FusedDraftPlacement.from_counts(
            counts={"full": [1]}, regions={"full": region}
        )
        with get_parallel().override(attn_tp_size=1, attn_dcp_size=1):
            sub_pool, entry_bytes = _fused_plan(self._configurator(), placement, "full")
        kv = sub_pool.parts[0].geometry
        self.assertEqual(
            (len(sub_pool.layer_ids), kv.head_dim, kv.v_head_dim), (2, 192, 128)
        )
        self.assertEqual(_draft_geometry(sub_pool), _region_geometry(region))
        # Two layers of 4 x 192 K and 4 x 128 V values, then the draft's
        # 4 x 64 K and V, all BF16.
        self.assertEqual(entry_bytes, 2 * (1536 + 1024) + 1024)

    def test_the_swa_fused_price_reads_this_runners_window_layers(self):
        region = DenseDraftRegion(
            lane_num=1, head_num=4, head_dim=64, store_dtype=_DTYPE
        )
        placement = FusedDraftPlacement.from_counts(
            counts={"window_128": [1]},
            regions={"window_128": region},
        )
        with get_parallel().override(attn_tp_size=1, attn_dcp_size=1):
            sub_pool, entry_bytes = _fused_plan(
                self._configurator(), placement, "window_128"
            )
        kv = sub_pool.parts[0].geometry
        self.assertEqual(
            (len(sub_pool.layer_ids), kv.head_num, kv.head_dim, kv.v_head_dim),
            (2, 8, 192, 128),
        )
        self.assertEqual(_draft_geometry(sub_pool), _region_geometry(region))
        # Two layers of 8 x 192 K and 8 x 128 V values, then the draft's.
        self.assertEqual(entry_bytes, 2 * (3072 + 2048) + 1024)

    def test_mxfp8_scale_rows_are_the_targets_own(self):
        """A planned entry is priced only where rows the target does not write
        ride. With a draft in the window, the MXFP8 full sub-pool, whose scale
        rows the target writes, keeps None; the window prices two layers of
        8 x 128 K and V values with their 8 x 4 exponent bytes each, then the
        draft's rows."""
        cfg = self._configurator()
        cfg.kv_cache_dtype = torch.float8_e4m3fn
        cfg.kv_cache_dtype_str = "mxfp8"
        # MXFP8 rows take 128 values a head.
        cfg.model_config.head_dim = cfg.model_config.v_head_dim = 128
        cfg.model_config.swa_head_dim = cfg.model_config.swa_v_head_dim = 128
        region = DenseDraftRegion(
            lane_num=1, head_num=4, head_dim=64, store_dtype=_DTYPE
        )
        placement = FusedDraftPlacement.from_counts(
            counts={"window_128": [1]}, regions={"window_128": region}
        )
        with get_parallel().override(attn_tp_size=1, attn_dcp_size=1):
            entries = [
                _fused_plan(cfg, placement, name)[1] for name in ("full", "window_128")
            ]
        self.assertEqual(entries, [None, 2 * (2 * 1024 + 2 * 32) + 1024])

    def test_a_placement_planned_again_checks_no_layout_twice(self):
        """Sizing plans a fused placement more than once (each band's price,
        then the pool's build); each distinct layout is validated once, so a
        plan built again for the same placement checks none of its layouts
        again. Validating every plan's layouts turns this red."""
        from sglang.srt.mem_cache.kv.layout import unit

        region = DenseDraftRegion(
            lane_num=1, head_num=4, head_dim=64, store_dtype=_DTYPE
        )
        placement = FusedDraftPlacement.from_counts(
            counts={"full": [1], "window_128": [1]},
            regions={"full": region, "window_128": region},
        )
        cfg = self._configurator()
        unit.checked.cache_clear()
        with (
            get_parallel().override(attn_tp_size=1, attn_dcp_size=1),
            patch.object(
                kcc.KVCacheConfigurator,
                "_fused_draft_decision",
                return_value=FusedDraftDecision(placement=placement),
            ),
            patch.object(
                unit.UnitLayout,
                "validate",
                autospec=True,
                side_effect=unit.UnitLayout.validate,
            ) as validate,
        ):
            entries = cfg.planned_entry_bytes()
            checked = validate.call_count
            self.assertEqual(cfg.planned_entry_bytes(), entries)
        self.assertEqual(sorted(entries), ["full", "window_128"])
        self.assertEqual(checked, 2)
        self.assertEqual(validate.call_count, checked)


class _RawWindowDraft:
    """A draft architecture whose runner attends over its config's window."""


class _MinusOneWindowDraft:
    """A draft architecture attending over one less than its config's window."""

    @staticmethod
    def sliding_layer_window_size(config):
        return config.sliding_window - 1

    def get_attention_sliding_window_size(self):
        return self.sliding_layer_window_size(self.config)


class _InstanceOnlyDraft:
    """A draft architecture whose window rule reads the built model."""

    def get_attention_sliding_window_size(self):
        return self.config.sliding_window - 1


class TestFusedDraftDecision(CustomTestCase):
    """The target's boot decision over a host whose full sub-pool fuses."""

    def _decide(
        self,
        *,
        algorithm="EAGLE",
        draft_kv_dtype=None,
        host_kv_dtype=_DTYPE,
        kv_cache_dtype_flag="auto",
        draft_backend=None,
        target_backends=("triton", "triton"),
        tp_size=1,
        attn_cp_size=1,
        attn_dp_size=1,
        dcp_size=1,
        draft_mla=False,
        draft_hf_config=None,
        hicache=False,
        retraction_backup=None,
        draft_parallel_layout=None,
        is_hip=False,
        resolved_window=128,
        draft_window=None,
        draft_cls=None,
        draft_quant_config=_LIKE_HOST,
        quant_config_reads=None,
        draft_window_size=None,
        platform=None,
        draft_overrides=None,
        disaggregation_mode="null",
    ):
        """``draft_quant_config`` is the quant config the draft model keeps
        once built; by default one declaring an FP8 KV cache exactly when the
        host's dtype is FP8. ``quant_config_reads`` collects every read of it."""
        from sglang.srt.configs.model_config import AttentionArch
        from sglang.srt.mem_cache import kv_cache_configurator as kvc
        from sglang.srt.speculative import draft_worker_common

        cfg = kvc.KVCacheConfigurator.__new__(kvc.KVCacheConfigurator)
        # The window the runner resolved for its layers.
        cfg.sliding_window_size = resolved_window
        cfg.draft_parallel_layout = draft_parallel_layout
        # The version of the weights the draft's loader selected.
        cfg.draft_weights_version = "a" * 40
        cfg.is_hybrid_swa = True
        cfg.is_hybrid_swa_compress = False
        cfg.mambaish_config = None
        cfg.use_mla_backend = False
        cfg.is_draft_worker = False
        cfg.spec_algorithm = SpeculativeAlgorithm.from_string(algorithm)
        # A hybrid sliding-window host: one full and one window layer, whose
        # declarations name the sub-pools the draft may fuse into.
        cfg.layer_info = SimpleNamespace(
            start_layer=0,
            end_layer=2,
            full_attention_layer_ids=[0],
            swa_attention_layer_ids=[1],
        )
        cfg.model_config = SimpleNamespace(
            is_multi_layer_eagle=False,
            sliding_window_size=128,
            hf_config=SimpleNamespace(architectures=["GptOssForCausalLM"]),
            get_num_kv_heads=lambda tp, dcp: 4,
            head_dim=64,
            v_head_dim=64,
            get_swa_num_kv_heads=lambda tp: 4,
            swa_head_dim=64,
            swa_v_head_dim=64,
        )
        cfg.kv_cache_dtype = host_kv_dtype
        cfg.kv_cache_dtype_str = kv_cache_dtype_flag
        cfg.spec_aux_config = SimpleNamespace(
            eagle_draft_num_layers=1,
            draft_kv_num_layers=1,
            dflash_draft_num_layers=1,
            draft_model_config=SimpleNamespace(
                model_path="draft-model",
                revision="test-revision",
                is_hybrid_swa=draft_window is not None,
                swa_attention_layer_ids=[0],
                sliding_window_size=draft_window,
                attention_chunk_size=None,
                get_swa_num_kv_heads=lambda tp: max(1, 4 // tp),
                swa_head_dim=64,
                swa_v_head_dim=64,
                is_compressed_kv_arch=False,
                num_nextn_predict_layers=None,
                get_num_kv_heads=lambda tp: max(1, 4 // tp),
                head_dim=64,
                v_head_dim=64,
                dtype=torch.bfloat16,
                attention_arch=AttentionArch.MLA if draft_mla else AttentionArch.MHA,
                kv_lora_rank=8,
                qk_rope_head_dim=4,
                num_hidden_layers=1,
                disable_hybrid_swa_memory=False,
                hf_config=draft_hf_config
                or SimpleNamespace(
                    architectures=["BailingMoeForCausalLMNextN"],
                    sliding_window=draft_window,
                ),
            ),
        )
        memory = SimpleNamespace(
            enable_unified_memory=True, enable_hierarchical_cache=hicache
        )
        spec = SimpleNamespace(
            speculative_num_steps=1,
            speculative_draft_kv_cache_dtype=draft_kv_dtype,
            speculative_draft_attention_backend=draft_backend,
            speculative_draft_window_size=draft_window_size,
        )
        for name, value in (draft_overrides or {}).items():
            setattr(cfg.spec_aux_config.draft_model_config, name, value)
        if draft_quant_config is _LIKE_HOST:
            draft_quant_config = (
                SimpleNamespace(kv_cache_quant_algo="FP8")
                if host_kv_dtype == torch.float8_e4m3fn
                else None
            )

        def read_draft_quant_config(draft_model_config):
            self.assertIs(draft_model_config, cfg.spec_aux_config.draft_model_config)
            if quant_config_reads is not None:
                quant_config_reads.append(draft_model_config)
            return draft_quant_config

        with (
            published_topology(
                tp_size=tp_size,
                attn_cp_size=attn_cp_size,
                attn_dp_size=attn_dp_size,
            ),
            patch.object(kvc, "get_memory", return_value=memory),
            patch.object(kvc, "_draft_quant_config", read_draft_quant_config),
            patch.object(kvc, "_is_hip", is_hip),
            patch.object(
                kvc,
                "get_disagg",
                return_value=SimpleNamespace(
                    disaggregation_decode_retraction_backup=retraction_backup,
                    disaggregation_mode=disaggregation_mode,
                ),
            ),
            patch.object(kvc, "get_spec", return_value=spec),
            patch.object(
                kvc,
                "get_model",
                return_value=SimpleNamespace(kv_cache_dtype=kv_cache_dtype_flag),
            ),
            patch.object(kvc, "attention_backends", return_value=target_backends),
            patch.object(draft_worker_common, "get_spec", return_value=spec),
            patch.object(
                draft_worker_common, "attention_backends", return_value=target_backends
            ),
            patch("sglang.srt.configs.hybrid_arch.mambaish_config", return_value=None),
            get_parallel().override(attn_dcp_size=dcp_size),
            override_platform(is_xpu=False, is_hip=False, **(platform or {})),
            patch(
                "sglang.srt.model_loader.utils.get_model_architecture",
                return_value=(draft_cls or _RawWindowDraft, "Draft"),
            ),
        ):
            return cfg._fused_draft_decision()

    def test_a_fused_draft_is_named_by_the_weights_its_loader_selected(self):
        """A fused draft's L3 producer is the version of the weights the
        draft's loader selected. When the loader names none, each load names
        its own, the same for every placement it asks for."""
        from sglang.srt.mem_cache import kv_cache_configurator as kvc

        placement = self._decide().placement
        self.assertIsNotNone(placement)
        self.assertEqual(placement.source, "a" * 40)
        loads = []
        for _ in range(2):
            load = kvc.KVCacheConfigurator.__new__(kvc.KVCacheConfigurator)
            load.draft_weights_version = load._draft_load_producer = None
            loads.append(load)
        with self.assertLogs(kvc.logger, "WARNING"):
            names = [load._draft_producer() for load in loads]
        self.assertNotEqual(names[0], names[1])
        self.assertEqual(loads[0]._draft_producer(), names[0])

    def test_a_draft_window_is_placed_by_the_drafts_own_rule(self):
        # The target states 128 and attends over 127. A draft window shares the
        # target's sub-pool only when its own rule resolves it to 127.
        for draft_cls, stated, host, band in (
            (_MinusOneWindowDraft, 128, "window_127", None),
            (_RawWindowDraft, 128, None, "window_128"),
            (_RawWindowDraft, 127, "window_127", None),
            (_MinusOneWindowDraft, 65, None, "window_64"),
            (_RawWindowDraft, 64, None, "window_64"),
            (_MinusOneWindowDraft, 257, None, "window_256"),
            (_RawWindowDraft, 256, None, "window_256"),
        ):
            with self.subTest(draft=draft_cls.__name__, stated=stated):
                decision = self._decide(
                    resolved_window=127, draft_window=stated, draft_cls=draft_cls
                )
                placement = decision.placement
                self.assertIsNotNone(placement, decision.declined)
                if host is not None:
                    self.assertEqual(placement.hosts(), (host,))
                else:
                    self.assertEqual(placement.hosts(), (band,))
                    self.assertEqual(
                        placement.parts[band].lifetime.window, int(band.split("_")[1])
                    )

    def _all_window_dflash_decision(
        self, *, sliding_window=128, layer_types=None, **kwargs
    ):
        options = dict(
            algorithm="DFLASH",
            draft_backend="trtllm_mha",
            resolved_window=127,
            draft_hf_config=SimpleNamespace(
                architectures=["DFlashDraftModel"],
                layer_types=layer_types or ["sliding_attention"],
                sliding_window=sliding_window,
            ),
            draft_cls=_MinusOneWindowDraft,
            platform={"is_cuda": True},
        )
        options.update(kwargs)
        return self._decide(**options)

    def _all_window_dflash(self, **kwargs):
        return self._all_window_dflash_decision(**kwargs).placement

    def test_an_all_window_dflash_draft_is_placed_on_a_window_band(self):
        for draft_backend in ("trtllm_mha", "fa4"):
            with self.subTest(draft_backend):
                placement = self._all_window_dflash(draft_backend=draft_backend)
                self.assertEqual(placement.hosts(), ("window_127",))
        placement = self._all_window_dflash(sliding_window=65)
        self.assertEqual(placement.hosts(), ("window_64",))

    def test_an_all_window_dflash_draft_stays_full_unless_eligible(self):
        """A one-token window resolves to zero and cannot use a window band."""
        for name, kwargs, reason, fixable_by_draft in (
            ("window of one token", dict(sliding_window=1), "resolves to 0", True),
            ("not CUDA", dict(platform={"is_cuda": False}), "needs CUDA", False),
            ("EAGLE", dict(algorithm="EAGLE"), "needs DFLASH", False),
            (
                "no window index path",
                dict(draft_backend="triton"),
                "backend 'triton'",
                False,
            ),
            (
                "a full-attention layer",
                dict(layer_types=["full_attention"]),
                "declares sliding_attention",
                True,
            ),
            (
                "explicit draft window",
                dict(draft_window_size=64),
                "--speculative-draft-window-size=64",
                False,
            ),
            ("MLA draft", dict(draft_mla=True), "MLA", False),
            ("attention DP", dict(tp_size=2, attn_dp_size=2), "attention DP", False),
            (
                "attention CP",
                dict(tp_size=2, attn_cp_size=2),
                "attention CP size is 2",
                False,
            ),
            ("decode CP", dict(dcp_size=2), "DCP size is 2", False),
            (
                "draft window memory off",
                dict(draft_overrides={"disable_hybrid_swa_memory": True}),
                "hybrid SWA memory is disabled",
                False,
            ),
            (
                "window geometry differs",
                dict(draft_overrides={"swa_head_dim": 32}),
                "KV geometry differs",
                False,
            ),
            (
                "window KV heads differ",
                dict(draft_overrides={"get_swa_num_kv_heads": lambda tp: 2}),
                "KV geometry differs",
                False,
            ),
        ):
            with self.subTest(name):
                placement = self._all_window_dflash(**kwargs)
                self.assertIsNotNone(placement)
                self.assertEqual(placement.hosts(), ("full",))
                declined = self._all_window_dflash_decision(
                    disaggregation_mode="prefill", **kwargs
                ).declined
                self.assertIn("would use ['full']", declined)
                self.assertIn(reason, declined)
                self.assertEqual(
                    "Use an all-sliding-window" in declined, fixable_by_draft
                )

    def test_a_draft_resolving_mxfp8_kv_is_declined(self):
        """A draft region stores no block scales, so a draft whose KV resolves
        to mxfp8, inherited or explicit, does not fuse."""
        for name, kwargs in (
            ("inherited", dict(kv_cache_dtype_flag="mxfp8")),
            ("explicit", dict(draft_kv_dtype="mxfp8")),
        ):
            with self.subTest(name):
                decision = self._all_window_dflash_decision(**kwargs)
                self.assertIsNone(decision.placement)
                self.assertIn("mxfp8", decision.declined)
                self.assertIn("--speculative-draft-kv-cache-dtype", decision.declined)

    def test_an_fa4_dflash_draft_over_mxfp8_keeps_a_plain_region(self):
        """fa4 resolves the draft's KV to the model dtype, so it still fuses."""
        placement = self._all_window_dflash(
            draft_backend="fa4", kv_cache_dtype_flag="mxfp8"
        )
        self.assertIsNotNone(placement)
        (host,) = placement.hosts()
        self.assertEqual(placement.region(host).resolved_kv_dtype(), torch.bfloat16)

    def test_pd_admits_only_a_draft_in_the_target_window_sub_pools(self):
        for mode in ("prefill", "decode"):
            with self.subTest(mode=mode, draft="target window"):
                decision = self._all_window_dflash_decision(disaggregation_mode=mode)
                self.assertEqual(decision.placement.hosts(), ("window_127",))
            for name, kwargs, reason, fixable_by_draft in (
                (
                    "full band",
                    dict(draft_window_size=64),
                    "window-size=64 is set",
                    False,
                ),
                (
                    "own window band",
                    dict(sliding_window=65),
                    "(draft-only: ['window_64']) because 1 sliding-window draft "
                    "layer(s) need a band of their own: its window 64 differs from "
                    "the target's windows [127]",
                    True,
                ),
            ):
                with self.subTest(mode=mode, draft=name):
                    self.assertIsNotNone(self._all_window_dflash(**kwargs))
                    decision = self._all_window_dflash_decision(
                        disaggregation_mode=mode, **kwargs
                    )
                    self.assertIsNone(decision.placement)
                    self.assertRegex(
                        decision.declined, "share the target's sliding-window"
                    )
                    self.assertIn(reason, decision.declined)
                    self.assertEqual(
                        "Use an all-sliding-window" in decision.declined,
                        fixable_by_draft,
                    )

    def test_pd_refusal_names_every_layer_kind_off_the_target_windows(self):
        from sglang.srt.mem_cache.layout.fused_draft import (
            PlacementContext,
            draft_kv_profile,
            place_fused_draft,
            window_sharing_refusal,
        )

        draft = SimpleNamespace(
            is_hybrid_swa=True,
            is_compressed_kv_arch=False,
            swa_attention_layer_ids=[1],
            num_nextn_predict_layers=None,
            attention_arch=None,
            get_num_kv_heads=lambda tp: 4,
            get_swa_num_kv_heads=lambda tp: 4,
            head_dim=64,
            v_head_dim=64,
            swa_head_dim=64,
            swa_v_head_dim=64,
        )
        with patch("sglang.srt.configs.hybrid_arch.mambaish_config", return_value=None):
            profile = draft_kv_profile(draft, num_layers=2, attn_tp_size=1, window=64)
        for name, ctx, hosts, hint in (
            (
                "matching target window",
                PlacementContext(
                    target_lifetimes=(FullLifetime(), WindowLifetime(window=64))
                ),
                "['full', 'window_64']",
                True,
            ),
            (
                "target window 127",
                PlacementContext(
                    target_lifetimes=(FullLifetime(), WindowLifetime(window=127))
                ),
                "['full', 'window_64'] (draft-only: ['window_64'])",
                True,
            ),
            (
                "no target window",
                PlacementContext(target_lifetimes=(FullLifetime(),)),
                "['full', 'window_64'] (draft-only: ['window_64'])",
                False,
            ),
        ):
            with self.subTest(name):
                placement = place_fused_draft(
                    profile=profile, num_runners=1, ctx=ctx, store_dtype=_DTYPE
                ).placement
                refusal = window_sharing_refusal(
                    placement=placement, profile=profile, ctx=ctx, window_miss=None
                )
                self.assertIn(f"would use {hosts} because", refusal)
                self.assertIn("1 draft layer(s) are full-attention layers", refusal)
                self.assertEqual(
                    "need a band of their own" in refusal, "draft-only" in hosts
                )
                self.assertEqual("Use an all-sliding-window" in refusal, hint)

    def test_a_draft_window_known_only_once_built_is_refused(self):
        with self.assertRaisesRegex(ValueError, "sliding_layer_window_size"):
            self._decide(
                resolved_window=127, draft_window=128, draft_cls=_InstanceOnlyDraft
            )

    def test_fused_placement_uses_resolved_width_for_every_protocol(self):
        from sglang.srt.configs.draft_parallel import DraftParallelLayout

        layout = DraftParallelLayout(tp_group=None, attn_tp_size=2)
        for algorithm in ("EAGLE", "DFLASH", "DSPARK"):
            with self.subTest(algorithm=algorithm):
                decision = self._decide(
                    algorithm=algorithm, tp_size=4, draft_parallel_layout=layout
                )
                self.assertIsNotNone(decision.placement, decision.declined)
                self.assertEqual(decision.placement.region("full").head_num, 2)

    def test_cp_draft_placement_keeps_dp_isolated(self):
        for algorithm, cp, dp, heads in (
            ("DFLASH", 1, 1, 1),
            ("DFLASH", 4, 1, 1),
            ("DFLASH", 2, 2, 4),
            ("EAGLE", 4, 1, 4),
            ("DSPARK", 4, 1, 4),
        ):
            with self.subTest(algorithm=algorithm, cp=cp, dp=dp):
                decision = self._decide(
                    algorithm=algorithm,
                    tp_size=4,
                    attn_cp_size=cp,
                    attn_dp_size=dp,
                )
                self.assertIsNotNone(decision.placement, decision.declined)
                self.assertEqual(decision.placement.region("full").head_num, heads)

    def test_a_draft_kv_dtype_unlike_the_host_fuses_in_its_own_dtype(self):
        """A fused region has typed views of its own, so an explicit draft
        dtype other than the host's fuses, with the region priced and viewed
        in the draft's dtype; one that matches the host's fuses as before."""
        placed = self._decide(draft_kv_dtype="auto")
        self.assertEqual(placed.placement.region("full").resolved_kv_dtype(), _DTYPE)
        for algorithm in ("EAGLE", "DFLASH"):
            with self.subTest(algorithm=algorithm):
                other = self._decide(algorithm=algorithm, draft_kv_dtype="fp8_e4m3")
                self.assertIsNotNone(other.placement, other.declined)
                self.assertEqual(
                    other.placement.region("full").resolved_kv_dtype(),
                    torch.float8_e4m3fn,
                )
                same = self._decide(
                    algorithm=algorithm,
                    draft_kv_dtype="fp8_e4m3",
                    host_kv_dtype=torch.float8_e4m3fn,
                    kv_cache_dtype_flag="fp8_e4m3",
                )
                self.assertEqual(
                    same.placement.region("full").resolved_kv_dtype(),
                    torch.float8_e4m3fn,
                )

    def test_the_region_takes_the_dtype_the_draft_resolves(self):
        """The region's dtype is the one the draft runner resolves for itself
        by the KV dtype rules; the fused decision never asks the backend. A
        DFLASH draft on fa4 resolves its compute dtype over an fp8 host (fa4
        reads K in Q's dtype), on triton the host's fp8; over a bf16 host both
        keep bf16. The same holds when the host's fp8 came from `auto`."""
        for host_kv_dtype, flag in (
            (torch.float8_e4m3fn, "fp8_e4m3"),
            (torch.float8_e4m3fn, "auto"),
            (torch.bfloat16, "auto"),
        ):
            for draft_backend, fp8_region in (
                ("fa4", torch.bfloat16),
                ("triton", None),
            ):
                with self.subTest(host=host_kv_dtype, flag=flag, backend=draft_backend):
                    decision = self._decide(
                        algorithm="DFLASH",
                        draft_backend=draft_backend,
                        host_kv_dtype=host_kv_dtype,
                        kv_cache_dtype_flag=flag,
                    )
                    self.assertIsNotNone(decision.placement, decision.declined)
                    expected = (
                        host_kv_dtype
                        if host_kv_dtype == torch.bfloat16 or fp8_region is None
                        else fp8_region
                    )
                    self.assertEqual(
                        decision.placement.region("full").resolved_kv_dtype(),
                        expected,
                    )

    def test_an_auto_draft_dtype_sizes_the_region_as_the_loaded_draft_resolves(self):
        """BUG REGRESSION. The region is sized in the dtype the loaded draft
        resolves: an `auto` reads the quant config the draft will keep, an
        explicit dtype never does; a BF16 MTP head over an FP8-KV target was
        sized FP8 and failed to bind."""
        from sglang.srt.mem_cache.kv_cache_dtype import configure_kv_cache_dtype

        fp8_kv = SimpleNamespace(kv_cache_quant_algo="FP8")
        for flag, host, draft_flag, kept, region in (
            # The draft keeps the checkpoint's FP8 KV declaration.
            ("auto", torch.float8_e4m3fn, None, fp8_kv, torch.float8_e4m3fn),
            # The draft keeps no quant config: an MTP head in BF16.
            ("auto", torch.float8_e4m3fn, None, None, torch.bfloat16),
            ("auto", torch.float8_e4m3fn, "auto", None, torch.bfloat16),
            # The draft's `auto` replaces an explicit target dtype.
            ("fp8_e4m3", torch.float8_e4m3fn, "auto", None, torch.bfloat16),
            ("bf16", torch.bfloat16, "auto", fp8_kv, torch.float8_e4m3fn),
            # Explicit dtypes never read the quant config.
            ("fp8_e4m3", torch.float8_e4m3fn, None, None, torch.float8_e4m3fn),
            ("auto", torch.float8_e4m3fn, "bf16", fp8_kv, torch.bfloat16),
        ):
            with self.subTest(flag=flag, draft_flag=draft_flag, kept=kept):
                reads = []
                decision = self._decide(
                    kv_cache_dtype_flag=flag,
                    host_kv_dtype=host,
                    draft_kv_dtype=draft_flag,
                    draft_quant_config=kept,
                    quant_config_reads=reads,
                )
                self.assertIsNotNone(decision.placement, decision.declined)
                # What the draft worker resolves once its model has loaded.
                _, resolved = configure_kv_cache_dtype(
                    server_args_kv_cache_dtype=flag,
                    quant_config=kept,
                    model_dtype=_DTYPE,
                    is_draft_worker=True,
                    is_dflash=False,
                    speculative_draft_attention_backend=None,
                    speculative_draft_kv_cache_dtype=draft_flag,
                )
                self.assertEqual(resolved, region)
                self.assertEqual(
                    decision.placement.region("full").resolved_kv_dtype(), region
                )
                self.assertEqual(len(reads), int((draft_flag or flag) == "auto"))

    def test_no_draft_backend_keeps_the_private_pool(self):
        """A fused draft reads its rows through the target's views and id
        spaces, so the draft's backend, named or inherited, never decides
        whether it fuses."""
        self.assertIsNotNone(
            self._decide(algorithm="EAGLE", draft_backend="flashmla").placement
        )
        for target_backends in (("fa4", "fa4"), ("fa3", "flashmla")):
            for algorithm in ("EAGLE", "DSPARK"):
                decision = self._decide(
                    algorithm=algorithm, target_backends=target_backends
                )
                self.assertIsNotNone(decision.placement, (algorithm, target_backends))

    def test_mla_draft_storage_matches_its_dcp_execution(self):
        """An MLA draft reader shards KV; its storage must not expand those pages."""
        for width in (2, 4):
            with self.subTest(dcp=width):
                decision = self._decide(
                    dcp_size=width, draft_mla=True, draft_backend="cutedsl_mla"
                )
                self.assertIsNotNone(decision.placement, decision.declined)
                self.assertEqual(decision.placement.region("full").token_replicas, 1)

    def test_dsa_draft_placement_preserves_platform_execution_policy(self):
        """DSA NextN stays replicated on CUDA and sharded on ROCm."""
        from transformers import PretrainedConfig

        config = PretrainedConfig(
            architectures=["DeepseekV3ForCausalLMNextN"], index_topk=256
        )
        for hip, replicas in ((False, 4), (True, 1)):
            with (
                self.subTest(hip=hip),
                patch("sglang.srt.configs.model_config.is_hip", return_value=hip),
            ):
                decision = self._decide(
                    dcp_size=4,
                    draft_mla=True,
                    draft_hf_config=config,
                    draft_backend="cutedsl_mla",
                )
                self.assertEqual(
                    decision.placement.region("full").token_replicas, replicas
                )

    def test_npu_mla_draft_preserves_global_slot_layout(self):
        """Ascend draft attention does not consume the target's DCP metadata."""
        with patch("sglang.srt.configs.model_config.is_npu", return_value=True):
            decision = self._decide(
                dcp_size=4, draft_mla=True, draft_backend="cutedsl_mla"
            )
        self.assertEqual(decision.placement.region("full").token_replicas, 4)

    def test_private_mla_pool_pages_match_its_execution(self):
        """A sharded MLA draft must not multiply its physical page size by DCP."""
        from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
        from sglang.srt.runtime_context import publish
        from sglang.srt.server_args import ServerArgs

        args = ServerArgs(model_path="dummy", device="cpu", page_size=64)
        args._mamba_cache_chunk_size = 64
        publish(args, role="tokenizer")
        cfg = KVCacheConfigurator.__new__(KVCacheConfigurator)
        cfg.is_draft_worker = True
        cfg.use_mla_backend = True
        cfg.model_config = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["BailingMoeForCausalLMNextN"])
        )
        for width in (2, 4):
            with self.subTest(dcp=width), get_parallel().override(attn_dcp_size=width):
                self.assertEqual(cfg.loc_space_scale, 1)
                self.assertEqual(cfg.pool_page_size, 64)

    def test_dcp_prices_a_replicated_draft_region(self):
        for algorithm in ("DSPARK", "EAGLE"):
            decision = self._decide(
                algorithm=algorithm, dcp_size=2, draft_backend="flashinfer"
            )
            self.assertIsNotNone(decision.placement, decision.declined)
            self.assertEqual(decision.placement.region("full").token_replicas, 2)

    def test_sharded_triton_draft_is_rejected_before_pool_build(self):
        """A translated draft cannot use Triton's raw sharded KV read/write indices."""
        for algorithm, backend, inherited in (
            ("EAGLE", "triton", ("cutedsl_mla", "cutedsl_mla")),
            ("EAGLE", None, ("triton", "triton")),
            ("EAGLE", None, ("flashinfer", "triton")),
            ("DFLASH", "triton", ("cutedsl_mla", "cutedsl_mla")),
            ("DSPARK", "triton", ("cutedsl_mla", "cutedsl_mla")),
        ):
            with self.subTest(
                algorithm=algorithm, backend=backend, inherited=inherited
            ):
                decision = self._decide(
                    algorithm=algorithm,
                    draft_backend=backend,
                    target_backends=inherited,
                    dcp_size=2,
                )
                with self.assertRaisesRegex(
                    ValueError, "Triton draft attention with DCP"
                ):
                    kcc.KVCacheConfigurator._fused_draft_for_pool_factory(
                        None, decision
                    )

    def test_replicated_triton_draft_keeps_unified_storage(self):
        """HIP DSPARK consumes full token rows even when the target executes DCP."""
        decision = self._decide(
            algorithm="DSPARK", draft_backend="triton", dcp_size=2, is_hip=True
        )
        self.assertIsNotNone(decision.placement, decision.declined)
        self.assertEqual(decision.placement.region("full").token_replicas, 2)
        decision = self._decide(draft_backend="triton", dcp_size=1)
        self.assertIsNotNone(decision.placement, decision.declined)


if __name__ == "__main__":
    unittest.main()
