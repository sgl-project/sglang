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

import msgspec
import torch

from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.mem_cache.kv.decl import (
    FullLifetime,
    MHAGeometry,
    MLAGeometry,
    StateGeometry,
    StateLifetime,
    WindowLayers,
    WindowLifetime,
    kv_layer_decls,
    shared_lifetime,
    target_lifetimes,
)
from sglang.srt.mem_cache.kv.layout.state import draft_state_entry_layout
from sglang.srt.mem_cache.kv.plan import plan_kv_storage
from sglang.srt.mem_cache.kv_cache_configurator import configurator as kcc
from sglang.srt.mem_cache.layout.fused_draft import (
    LAYER_FULL,
    LAYER_STATE,
    LAYER_WINDOW,
    DraftKVGeometry,
    DraftKVProfile,
    DraftLayerSet,
    DraftStateGeometry,
    FusedDraftDecision,
    FusedDraftPlacement,
    PlacementContext,
    RunnerLanes,
    draft_kv_profile,
    place_fused_draft,
)
from sglang.srt.mem_cache.layout.token_major import draft_rows, draft_rows_bytes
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
        self.assertNotIn("full", placement.parts)
        self.assertEqual(placement.parts["window_128"].lane_num, 3)
        self.assertEqual(
            placement.parts["window_128"].geometry.head_num, _WINDOW.head_num
        )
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
        self.assertEqual(placement.parts["full"].lane_num, 2)
        self.assertEqual(placement.parts["window_64"].lane_num, 1)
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
            self.assertNotIn("full", placement.parts)
            self.assertEqual(placement.parts[name].lifetime.window, window)
            self.assertEqual(placement.parts[name].lane_num, 2)
            self.assertEqual(placement.lanes_for(1, name), range(1, 2))

    def test_distinct_lifetimes_keep_different_geometries(self):
        decision = _place(
            _profile(num_layers=2, window_layer_ids=(1,), window=256),
            target_window=128,
        )
        self.assertIsNotNone(decision.placement, decision.declined)
        self.assertEqual(decision.placement.hosts(), ("full", "window_256"))
        self.assertNotEqual(
            decision.placement.parts["full"].geometry.head_num,
            decision.placement.parts["window_256"].geometry.head_num,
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
        self.assertEqual(placement.parts["mamba"].lane_num, 3)
        self.assertEqual(
            placement.parts["mamba"].geometry,
            StateGeometry(**msgspec.structs.asdict(_STATE)),
        )
        # Three lanes have 96 bytes of conv payload; temporal rows begin at
        # the next 64-byte boundary, followed by three 256-byte state rows.
        self.assertEqual(
            draft_state_entry_layout(placement.parts["mamba"]).entry_bytes,
            128 + 3 * 256,
        )
        for r in range(3):
            self.assertEqual(placement.lanes_for(r, "mamba"), range(r, r + 1))
        # A replicated head carries every state layer per runner.
        placement = _place(
            _profile(num_layers=2, state_layer_ids=(0, 1)),
            num_runners=2,
            host_names=_HOSTS_TRI,
        ).placement
        self.assertEqual(placement.parts["mamba"].lane_num, 4)
        self.assertEqual(placement.lanes_for(1, "mamba"), range(2, 4))

    def test_recurrent_draft_requires_a_target_checkpoint_policy(self):
        """Storage geometry cannot supply a missing recurrent checkpoint execution path."""
        decision = _place(_profile(state_layer_ids=(0,)), host_names=_HOSTS)
        self.assertIsNone(decision.placement)
        self.assertIn("checkpoint policy", decision.declined)
        with self.assertRaisesRegex(ValueError, "checkpoint policy"):
            kcc.KVCacheConfigurator._fused_draft_for_pool_factory(None, decision)

    def test_short_rows_reserve_padding_between_parts(self):
        part = _place(_profile(head_dim=5, v_head_dim=5)).placement.parts["full"]
        self.assertEqual(draft_rows_bytes(part), 96)
        k, v = draft_rows(part, 64)
        self.assertEqual((k.row_bytes(), v.row_bytes()), (40, 40))
        self.assertEqual((k.offset_bytes, v.offset_bytes), (64, 112))

    def test_asymmetric_rows_fuse_with_their_v_width(self):
        placement = _place(_profile(head_dim=64, v_head_dim=32)).placement
        self.assertIsNotNone(placement)
        self.assertEqual(placement.parts["full"].geometry.v_head_dim, 32)
        self.assertEqual(draft_rows_bytes(placement.parts["full"]), 4 * (64 + 32) * 2)

    def test_short_v_rows_have_their_own_padding(self):
        part = _place(_profile(head_dim=64, v_head_dim=5)).placement.parts["full"]
        self.assertEqual(draft_rows_bytes(part), 512 + 48)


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
            geometries={
                **{h: p.geometry for h, p in placement.parts.items()},
                "window_32": placement.parts["full"].geometry,
            },
            lifetimes={"window_32": WindowLifetime(window=16)},
        )
        with self.assertRaisesRegex(ValueError, "window_32"):
            plan_kv_storage(decls, page_size=4, fused_draft=unknown)


class TestDraftKVProfile(CustomTestCase):
    def test_mla_window_routing_keeps_latent_geometry(self):
        """A routed window uses the draft's MLA row layout, just like FULL."""
        from sglang.srt.mem_cache.layout.fused_draft import (
            DraftMLAGeometry,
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
            self.assertIsInstance(placement.parts[host].geometry, MLAGeometry)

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
    def test_runner_ranges_must_tile_the_part(self):
        geometry = MHAGeometry(
            head_num=1, head_dim=8, v_head_dim=8, kv_cache_dtype=_DTYPE
        )
        two_lanes = FusedDraftPlacement.from_counts(
            counts={"full": [2]}, geometries={"full": geometry}
        ).parts
        with self.assertRaisesRegex(AssertionError, "must tile"):
            FusedDraftPlacement(
                runners=(RunnerLanes(ranges={"full": (0, 1)}),), parts=two_lanes
            )
        with self.assertRaisesRegex(AssertionError, "has draft lanes but no part"):
            FusedDraftPlacement(runners=(RunnerLanes(ranges={"full": (0, 1)}),))
        with self.assertRaisesRegex(AssertionError, "has layer counts but no geometry"):
            FusedDraftPlacement.from_counts(counts={"full": [1]}, geometries={})


def _fused_plan(cfg, placement, host):
    """``host``'s spec in the plan the pool is built from, and the fused entry
    the configurator prices for it."""
    from sglang.srt.mem_cache.kv.plan import plan_kv_storage

    # A slotted dataclass: the decision is patched on the class.
    with patch.object(
        kcc.KVCacheConfigurator,
        "_fused_draft_decision",
        return_value=FusedDraftDecision(placement=placement),
    ):
        entry_bytes = cfg.fused_entry_bytes(host)
    plan = plan_kv_storage(
        cfg._kv_layer_decls(), page_size=cfg.page_size, fused_draft=placement
    )
    return plan.sub_pool(host).spec, entry_bytes


class TestMambaHostPricing(CustomTestCase):
    """The mamba sub-pool's fused entry is priced from THIS runner's state
    layers, as the pool slices them; the whole model's list would also count
    other pipeline ranks'."""

    def test_a_mamba_part_prices_this_runners_state_layers(self):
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
        state = StateGeometry(
            conv_state_shapes=((2, 2),),
            conv_dtype=_DTYPE,
            temporal_state_shape=(2, 2),
            temporal_dtype=_DTYPE,
        )
        placement = FusedDraftPlacement.from_counts(
            counts={"mamba": [1]}, geometries={"mamba": state}
        )
        with get_parallel().override(attn_tp_size=1, attn_dcp_size=1):
            spec, entry_bytes = _fused_plan(cfg, placement, "mamba")
        self.assertEqual(spec.layer_num, 2)
        self.assertEqual(placement.parts["mamba"].geometry, state)
        self.assertIs(spec.draft_part, placement.parts["mamba"])
        self.assertEqual(entry_bytes, spec.entry_bytes())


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
        cfg.page_size = 1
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
        region = MHAGeometry(
            head_num=4, head_dim=64, v_head_dim=64, kv_cache_dtype=_DTYPE
        )
        placement = FusedDraftPlacement.from_counts(
            counts={"full": [1]}, geometries={"full": region}
        )
        with get_parallel().override(attn_tp_size=1, attn_dcp_size=1):
            spec, entry_bytes = _fused_plan(self._configurator(), placement, "full")
        self.assertEqual(
            (spec.layer_num, spec.head_dim, spec.v_head_dim), (2, 192, 128)
        )
        self.assertIs(spec.draft_part, placement.parts["full"])
        self.assertEqual(entry_bytes, spec.entry_bytes())

    def test_the_swa_fused_price_reads_this_runners_window_layers(self):
        region = MHAGeometry(
            head_num=4, head_dim=64, v_head_dim=64, kv_cache_dtype=_DTYPE
        )
        placement = FusedDraftPlacement.from_counts(
            counts={"window_128": [1]},
            geometries={"window_128": region},
        )
        with get_parallel().override(attn_tp_size=1, attn_dcp_size=1):
            spec, entry_bytes = _fused_plan(
                self._configurator(), placement, "window_128"
            )
        self.assertEqual(
            (spec.layer_num, spec.head_num, spec.head_dim, spec.v_head_dim),
            (2, 8, 192, 128),
        )
        self.assertIs(spec.draft_part, placement.parts["window_128"])
        self.assertEqual(entry_bytes, spec.entry_bytes())


class _RawWindowDraft:
    """A draft architecture whose runner attends over its config's window."""


class _MinusOneWindowDraft:
    """A draft architecture attending over one less than its config's window."""

    @staticmethod
    def sliding_layer_window_size(config):
        return config.sliding_window - 1

    def get_attention_sliding_window_size(self):
        return self.sliding_layer_window_size(self.config)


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
        resolved_window=128,
        draft_window=None,
        draft_cls=None,
        draft_quant_config=_LIKE_HOST,
        draft_window_size=None,
        platform=None,
        draft_overrides=None,
        disaggregation_mode="null",
        compress=False,
        draft_kv_ring=False,
        recurrent=False,
    ):
        """``draft_quant_config`` is the quant config the draft model keeps
        once built; by default one declaring an FP8 KV cache exactly when the
        host's dtype is FP8. ``quant_config_reads`` collects every read of it.
        ``recurrent``: the target has recurrent state, and the draft is a
        per-depth conv-chain head carrying a state block of its own."""
        from sglang.srt.configs.model_config import AttentionArch
        from sglang.srt.mem_cache.kv_cache_configurator import configurator as kvc
        from sglang.srt.speculative import draft_worker_common

        cfg = kvc.KVCacheConfigurator.__new__(kvc.KVCacheConfigurator)
        # The window the runner resolved for its layers.
        cfg.sliding_window_size = resolved_window
        cfg.draft_parallel_layout = draft_parallel_layout
        cfg.is_hybrid_swa = True
        cfg.is_hybrid_swa_compress = compress
        cfg.mambaish_config = _TRUNK_STATE if recurrent else None
        cfg.hybrid_gdn_config = None
        cfg.hybrid_kda_config = None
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
            # A compressed hybrid-SWA target reads its window geometry here.
            hf_text_config=SimpleNamespace(
                v_head_dim=64,
                swa_num_key_value_heads=4,
                swa_head_dim=64,
                swa_v_head_dim=64,
            ),
        )
        cfg.kv_cache_dtype = host_kv_dtype
        cfg.kv_cache_dtype_str = kv_cache_dtype_flag
        draft_model_config = SimpleNamespace(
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
        )
        memory = SimpleNamespace(
            enable_unified_memory=True, enable_hierarchical_cache=hicache
        )
        spec = SimpleNamespace(
            speculative_num_steps=1,
            speculative_draft_kv_cache_dtype=draft_kv_dtype,
            speculative_draft_attention_backend=draft_backend,
            speculative_draft_window_size=draft_window_size,
            speculative_dflash_draft_kv_ring=draft_kv_ring,
        )
        if recurrent:
            draft_overrides = dict(
                num_nextn_predict_layers=1,
                hf_text_config=SimpleNamespace(mtp_local_layer_ids=[0]),
                **(draft_overrides or {}),
            )
        for name, value in (draft_overrides or {}).items():
            setattr(draft_model_config, name, value)
        if draft_quant_config is _LIKE_HOST:
            draft_quant_config = (
                SimpleNamespace(kv_cache_quant_algo="FP8")
                if host_kv_dtype == torch.float8_e4m3fn
                else None
            )

        from sglang.srt.mem_cache.kv_cache_dtype import configure_kv_cache_dtype
        from sglang.srt.model_executor.model_runner_components.load_model_utils import (
            resolve_sliding_window_size,
        )

        with (
            published_topology(
                tp_size=tp_size,
                attn_cp_size=attn_cp_size,
                attn_dp_size=attn_dp_size,
            ),
            patch.object(kvc, "get_memory", return_value=memory),
            patch.object(kvc.sizing_helpers, "_is_hip", False),
            patch.object(
                kvc,
                "get_disagg",
                return_value=SimpleNamespace(
                    disaggregation_decode_retraction_backup=retraction_backup,
                    disaggregation_mode=disaggregation_mode,
                    enable_pd_role_switch=False,
                ),
            ),
            patch.object(kvc, "mamba_cache_chunk_size", return_value=64),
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
            patch(
                "sglang.srt.configs.hybrid_arch.mambaish_config",
                return_value=_TRUNK_STATE if recurrent else None,
            ),
            get_parallel().override(attn_dcp_size=dcp_size),
            override_platform(is_xpu=False, is_hip=False, **(platform or {})),
        ):
            # Resolve the live draft runner's own backend, KV dtype, and window
            # exactly as ModelRunner.__init__ does before pool allocation.
            resolved_draft_backend = (
                draft_worker_common.resolve_draft_worker_attention_backend(
                    algo_label="DFLASH" if cfg.spec_algorithm.is_dflash() else None
                )
                if cfg.spec_algorithm.is_dflash_family()
                else draft_backend
            )
            draft_kv_label, draft_resolved_dtype = configure_kv_cache_dtype(
                server_args_kv_cache_dtype=kv_cache_dtype_flag,
                quant_config=draft_quant_config,
                model_dtype=draft_model_config.dtype,
                is_draft_worker=True,
                is_dflash=cfg.spec_algorithm.is_dflash_family(),
                speculative_draft_attention_backend=resolved_draft_backend,
                speculative_draft_kv_cache_dtype=draft_kv_dtype,
                model_config=draft_model_config,
            )
            draft_model = (draft_cls or _RawWindowDraft)()
            draft_model.config = draft_model_config.hf_config
            draft_resolved_window = resolve_sliding_window_size(
                draft_model, draft_model_config
            )
            cfg.draft_runners = (
                SimpleNamespace(
                    model_config=draft_model_config,
                    layer_info=SimpleNamespace(num_effective_layers=1),
                    kv_cache_dtype=draft_resolved_dtype,
                    kv_cache_dtype_str=draft_kv_label,
                    draft_attention_backend=resolved_draft_backend,
                    sliding_window_size=draft_resolved_window,
                    use_mla_backend=draft_mla,
                    is_hybrid_swa=draft_model_config.is_hybrid_swa,
                    spec_algorithm=cfg.spec_algorithm,
                ),
            )
            return cfg._fused_draft_decision()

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
        for name, kwargs, reason in (
            ("window of one token", dict(sliding_window=1), "resolves to 0"),
            ("not CUDA", dict(platform={"is_cuda": False}), "needs CUDA"),
            ("EAGLE", dict(algorithm="EAGLE"), "needs DFLASH"),
            (
                "no window index path",
                dict(draft_backend="triton"),
                "backend 'triton'",
            ),
            (
                "a full-attention layer",
                dict(layer_types=["full_attention"]),
                "declares sliding_attention",
            ),
            (
                "explicit draft window",
                dict(draft_window_size=64),
                "--speculative-draft-window-size=64",
            ),
            ("MLA draft", dict(draft_mla=True), "MLA"),
            ("attention DP", dict(tp_size=2, attn_dp_size=2), "attention DP"),
            (
                "attention CP",
                dict(tp_size=2, attn_cp_size=2),
                "attention CP size is 2",
            ),
            ("decode CP", dict(dcp_size=2), "DCP size is 2"),
            (
                "draft window memory off",
                dict(draft_overrides={"disable_hybrid_swa_memory": True}),
                "hybrid SWA memory is disabled",
            ),
            (
                "window geometry differs",
                dict(draft_overrides={"swa_head_dim": 32}),
                "KV geometry differs",
            ),
            (
                "window KV heads differ",
                dict(draft_overrides={"get_swa_num_kv_heads": lambda tp: 2}),
                "KV geometry differs",
            ),
        ):
            with self.subTest(name):
                placement = self._all_window_dflash(**kwargs)
                self.assertIsNotNone(placement)
                self.assertEqual(placement.hosts(), ("full",))
                # PD carries the draft in the full sub-pool; the note says why
                # window placement did not apply.
                decision = self._all_window_dflash_decision(
                    disaggregation_mode="prefill", **kwargs
                )
                if name in ("attention DP", "attention CP"):
                    # PD keeps refusing a fused draft with attention DP or CP.
                    self.assertIn("without attention DP or CP", decision.declined)
                    continue
                self.assertIsNone(decision.declined)
                self.assertEqual(decision.placement.hosts(), ("full",))
                self.assertIn("rides in the full sub-pool", decision.note)
                self.assertIn(reason, decision.note)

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
        self.assertEqual(placement.parts[host].geometry.kv_cache_dtype, torch.bfloat16)

    def test_pd_carries_a_compressed_targets_draft_in_the_full_sub_pool(self):
        """A compressed hybrid-SWA target (MiMo-V2) takes no window placement,
        so its all-window DFLASH draft rides in the full sub-pool, whose whole
        envelope PD sends; a note says why window placement did not apply."""
        for mode in ("null", "prefill", "decode"):
            for name, kwargs in (
                ("same window", {}),
                ("another window", dict(sliding_window=65)),
            ):
                with self.subTest(mode=mode, draft=name):
                    decision = self._all_window_dflash_decision(
                        compress=True, disaggregation_mode=mode, **kwargs
                    )
                    self.assertIsNone(decision.declined)
                    self.assertEqual(decision.placement.hosts(), ("full",))
                    self.assertIn("rides in the full sub-pool", decision.note)
                    self.assertIn("compressed hybrid-SWA", decision.note)

    def test_a_draft_kv_ring_keeps_the_draft_out_of_the_arena(self):
        """With the DFLASH draft KV ring, the draft keeps its own fixed pool of
        window rows per request, so the arena places no draft part."""
        for mode in ("null", "prefill", "decode"):
            for name, kwargs in (
                ("target window", {}),
                ("compressed target", dict(compress=True, sliding_window=65)),
            ):
                with self.subTest(mode=mode, draft=name):
                    decision = self._all_window_dflash_decision(
                        draft_kv_ring=True, disaggregation_mode=mode, **kwargs
                    )
                    self.assertIsNone(decision.placement)
                    self.assertIsNone(decision.declined)

    def test_a_draft_in_full_or_window_sub_pools_is_placed_in_every_mode(self):
        for mode in ("null", "prefill", "decode"):
            with self.subTest(mode=mode, draft="target window"):
                decision = self._all_window_dflash_decision(disaggregation_mode=mode)
                self.assertEqual(decision.placement.hosts(), ("window_127",))
            with self.subTest(mode=mode, draft="own window band"):
                # A window that differs from the target's gets a draft-only
                # window band; PD sends it as its own wire entry.
                decision = self._all_window_dflash_decision(
                    disaggregation_mode=mode, sliding_window=65
                )
                self.assertIsNotNone(decision.placement, decision.declined)
                self.assertEqual(decision.placement.hosts(), ("window_64",))
            with self.subTest(mode=mode, draft="full band"):
                # Window placement does not apply (a set draft window): the
                # draft rides in the full sub-pool, whose envelope PD sends.
                decision = self._all_window_dflash_decision(
                    disaggregation_mode=mode, draft_window_size=64
                )
                self.assertIsNotNone(decision.placement, decision.declined)
                self.assertEqual(decision.placement.hosts(), ("full",))

    def test_pd_keeps_a_target_window_draft_under_attention_dp_or_cp(self):
        """A draft whose layers all share the target's window sub-pools stays
        admitted under PD with attention DP or CP, as before."""
        for kwargs in (
            dict(tp_size=2, attn_dp_size=2),
            dict(tp_size=2, attn_cp_size=2),
        ):
            with self.subTest(**kwargs):
                decision = self._decide(
                    draft_window=128, disaggregation_mode="prefill", **kwargs
                )
                self.assertIsNone(decision.declined)
                self.assertNotIn("full", decision.placement.hosts())

    def test_pd_carries_full_and_window_draft_parts(self):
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
        for name, ctx, hosts in (
            (
                "matching target window",
                PlacementContext(
                    target_lifetimes=(FullLifetime(), WindowLifetime(window=64))
                ),
                ("full", "window_64"),
            ),
            (
                "target window 127",
                PlacementContext(
                    target_lifetimes=(FullLifetime(), WindowLifetime(window=127))
                ),
                ("full", "window_64"),
            ),
            (
                "no target window",
                PlacementContext(target_lifetimes=(FullLifetime(),)),
                ("full", "window_64"),
            ),
            (
                "target window of unknown length",
                PlacementContext(
                    target_lifetimes=(FullLifetime(), WindowLifetime(window=None))
                ),
                ("full", "window_64"),
            ),
        ):
            with self.subTest(name):
                placement = place_fused_draft(
                    profile=profile, num_runners=1, ctx=ctx, store_dtype=_DTYPE
                ).placement
                refusal = window_sharing_refusal(placement=placement, ctx=ctx)
                self.assertEqual(placement.hosts(), hosts)
                if name in ("no target window", "target window of unknown length"):
                    # PD decode sizes its window paths by the target's windows.
                    self.assertIn("the target has no sliding-window", refusal)
                    continue
                self.assertIsNone(refusal)

    def test_pd_refuses_a_draft_carrying_recurrent_state(self):
        """PD carries no draft part in a state sub-pool, and says only that;
        aggregated, the state part rides in the target's state sub-pool."""
        for mode in ("null", "prefill", "decode"):
            with self.subTest(mode=mode):
                decision = self._decide(recurrent=True, disaggregation_mode=mode)
                if mode == "null":
                    self.assertIsNone(decision.declined)
                    self.assertEqual(decision.placement.hosts(), ("full", "mamba"))
                    continue
                self.assertIsNone(decision.placement)
                self.assertTrue(
                    decision.declined.endswith(
                        "this draft would use ['full', 'mamba'] because the draft "
                        "carries recurrent state."
                    ),
                    decision.declined,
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
                self.assertEqual(decision.placement.parts["full"].geometry.head_num, 2)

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
                self.assertEqual(
                    decision.placement.parts["full"].geometry.head_num, heads
                )

    def test_a_draft_kv_dtype_unlike_the_host_fuses_in_its_own_dtype(self):
        """A fused region has typed views of its own, so an explicit draft
        dtype other than the host's fuses, with the region priced and viewed
        in the draft's dtype; one that matches the host's fuses as before."""
        placed = self._decide(draft_kv_dtype="auto")
        self.assertEqual(placed.placement.parts["full"].geometry.kv_cache_dtype, _DTYPE)
        for algorithm in ("EAGLE", "DFLASH"):
            with self.subTest(algorithm=algorithm):
                other = self._decide(algorithm=algorithm, draft_kv_dtype="fp8_e4m3")
                self.assertIsNotNone(other.placement, other.declined)
                self.assertEqual(
                    other.placement.parts["full"].geometry.kv_cache_dtype,
                    torch.float8_e4m3fn,
                )
                same = self._decide(
                    algorithm=algorithm,
                    draft_kv_dtype="fp8_e4m3",
                    host_kv_dtype=torch.float8_e4m3fn,
                    kv_cache_dtype_flag="fp8_e4m3",
                )
                self.assertEqual(
                    same.placement.parts["full"].geometry.kv_cache_dtype,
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
                        decision.placement.parts["full"].geometry.kv_cache_dtype,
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
                decision = self._decide(
                    kv_cache_dtype_flag=flag,
                    host_kv_dtype=host,
                    draft_kv_dtype=draft_flag,
                    draft_quant_config=kept,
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
                    decision.placement.parts["full"].geometry.kv_cache_dtype, region
                )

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
                self.assertEqual(decision.placement.parts["full"].token_replicas, 1)

    def test_dsa_draft_placement_preserves_platform_execution_policy(self):
        """DSA NextN stays replicated on CUDA."""
        from transformers import PretrainedConfig

        config = PretrainedConfig(
            architectures=["DeepseekV3ForCausalLMNextN"], index_topk=256
        )
        with patch("sglang.srt.configs.model_config.is_hip", return_value=False):
            decision = self._decide(
                dcp_size=4,
                draft_mla=True,
                draft_hf_config=config,
                draft_backend="cutedsl_mla",
            )
            self.assertEqual(decision.placement.parts["full"].token_replicas, 4)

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
        cfg.token_to_kv_pool = None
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
            self.assertEqual(decision.placement.parts["full"].token_replicas, 2)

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


if __name__ == "__main__":
    unittest.main()
