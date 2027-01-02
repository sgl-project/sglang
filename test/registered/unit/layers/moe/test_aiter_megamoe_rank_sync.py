import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.eplb.expert_location_dispatch import ExpertLocationDispatchInfo
from sglang.srt.layers.moe import topk as topk_module
from sglang.srt.layers.moe.mega_moe_flydsl import _row_bound_kwargs
from sglang.srt.layers.moe.topk import TopKConfig
from sglang.srt.layers.moe.utils import MoeA2ABackend
from sglang.srt.runtime_context import get_context, get_flags
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=11, stage="base-b", runner_config="1-gpu-small-amd")


class _TakesMaxTokens:
    small_m_mtpr = 512
    large_m_available = False

    def forward(self, x, wts, ids, *, slice_output=True, max_tokens=None):
        pass


class _NoRowBound:
    def forward(self, x, wts, ids, *, slice_output=True):
        pass


_FLASH = (5120, 2304, 384)
_MEGA = "sglang.srt.layers.moe.mega_moe_flydsl"


def _flash_moe(**attrs):
    return SimpleNamespace(
        config=SimpleNamespace(
            hidden_size=_FLASH[0],
            num_experts_per_tok=6,
            moe_intermediate_size=_FLASH[1],
            swiglu_limit=0.0,
            num_hidden_layers=43,
        ),
        num_fused_shared_experts=0,
        experts=SimpleNamespace(num_experts=_FLASH[2]),
        **attrs,
    )


@pytest.fixture
def no_prefill_cp(monkeypatch):
    monkeypatch.setattr(f"{_MEGA}.is_dsa_enable_prefill_cp", lambda: False)


@pytest.fixture(autouse=True)
def one_count_per_dp_rank(monkeypatch):
    """The DP counts a test publishes hold one entry per DP rank of the group; no
    counts are attention TP."""
    import sglang.srt.layers.moe.mega_moe_flydsl as mega

    # MegaMoEV2 is the gfx950 op; gfx1250 builds MegaMoEGfx1250 instead.
    monkeypatch.setattr(mega, "_is_gfx1250", False)
    monkeypatch.setattr(
        mega, "dp_gather_width", lambda: len(mega.get_dp_global_num_tokens() or [0])
    )


def test_ranks_pass_the_widest_source_rank_as_max_tokens(monkeypatch, no_prefill_cp):
    path = f"{_MEGA}.get_dp_global_num_tokens"
    # Busy ranks, an idle rank with zero rows, and the MTPR clamp.
    monkeypatch.setattr(path, lambda: [16384, 10542, 0, 16384])
    for run_tokens in (16384, 10542, 0):
        assert _row_bound_kwargs(_TakesMaxTokens(), run_tokens, 16384) == {
            "max_tokens": 16384
        }
    assert _row_bound_kwargs(_TakesMaxTokens(), 0, 8192) == {"max_tokens": 8192}
    # Without synced DP counts every rank runs the same rows.
    monkeypatch.setattr(path, lambda: None)
    assert _row_bound_kwargs(_TakesMaxTokens(), 64, 512) == {"max_tokens": 64}


def test_aiter_without_max_tokens_keeps_the_per_call_default(
    monkeypatch, no_prefill_cp
):
    monkeypatch.setattr(f"{_MEGA}.get_dp_global_num_tokens", lambda: [300, 0])
    assert _row_bound_kwargs(_NoRowBound(), 0, 512) == {}


def test_prefill_cp_keeps_the_per_call_default(monkeypatch):
    monkeypatch.setattr(f"{_MEGA}.is_dsa_enable_prefill_cp", lambda: True)
    monkeypatch.setattr(f"{_MEGA}.get_dp_global_num_tokens", lambda: [300, 0])
    assert _row_bound_kwargs(_TakesMaxTokens(), 0, 512) == {}


def test_idle_flash_rank_enters_with_the_widest_rank_bound(monkeypatch, no_prefill_cp):
    import sglang.srt.layers.moe.mega_moe_flydsl as mega

    seen = {}

    class Op:
        small_m_mtpr = 512
        large_m_available = False

        def forward(self, x, wts, ids, *, slice_output=True, max_tokens=None):
            seen.update(rows=x.shape[0], max_tokens=max_tokens)
            return x

    monkeypatch.setattr(mega, "get_dp_global_num_tokens", lambda: [16384, 0, 9000])
    monkeypatch.setattr(mega, "_select_mtpr", lambda forward_batch: 16384)
    monkeypatch.setattr(mega, "_get_or_build_mega_moe", lambda *a, **k: Op())
    monkeypatch.setattr(mega, "_swap_layer_weights", lambda op, layer: None)
    moe = _flash_moe(
        routed_scaling_factor=1.0,
        routed_scaling_factor_fused_in_topk=True,
        layer_id=0,
        is_nextn=False,
    )
    mega._run_mega_routed(moe, torch.zeros(0, _FLASH[0]), None, None)
    assert seen == {"rows": 0, "max_tokens": 16384}


def test_all_idle_ranks_keep_the_staged_route(monkeypatch, no_prefill_cp):
    monkeypatch.setattr(f"{_MEGA}.get_dp_global_num_tokens", lambda: [0, 0])
    assert _row_bound_kwargs(_TakesMaxTokens(), 0, 8192) == {}


def test_each_layer_selects_its_layer_id_as_large_input_slot():
    import sglang.srt.layers.moe.mega_moe_flydsl as mega

    selected = []

    class Large(_TakesMaxTokens):
        large_m_available = True

        def select_layer_state(self, slot):
            selected.append(slot)

    class Staged(_TakesMaxTokens):
        def select_layer_state(self, slot):
            pytest.fail("no large-input route")

    for layer_id in (3, 7, 3):
        mega._select_layer_slot(Large(), layer_id)
    assert selected == [3, 7, 3]
    mega._select_layer_slot(Staged(), 7)


def test_mtp_layer_takes_a_slot_past_the_target_stack():
    import sglang.srt.layers.moe.mega_moe_flydsl as mega

    config = SimpleNamespace(num_hidden_layers=43)
    target = SimpleNamespace(config=config, layer_id=0, is_nextn=False)
    mtp = SimpleNamespace(config=config, layer_id=0, is_nextn=True)
    assert mega._layer_slot(target) == 0
    assert mega._layer_slot(mtp) == 43
    # Within the slots the instance is built with.
    assert mega._layer_slot(mtp) < 43 + mega._MTP_LAYER_SLOTS


def test_older_aiter_keeps_its_single_large_input_slot():
    import sglang.srt.layers.moe.mega_moe_flydsl as mega

    class OneSlot(_NoRowBound):
        # Built from AITER_MEGA_LARGE_M with the default single slot.
        large_m_available = True

        def select_layer_state(self, slot):
            pytest.fail("the instance was not built with a slot per layer")

    mega._select_layer_slot(OneSlot(), 7)
    # Before the large-input route there is no large_m_available to read.
    mega._select_layer_slot(_NoRowBound(), 7)


def test_max_tokens_is_the_dp_max_even_when_local_rows_exceed_it(
    monkeypatch, no_prefill_cp
):
    monkeypatch.setattr(f"{_MEGA}.get_dp_global_num_tokens", lambda: [300, 200])
    # Every rank passes the same bound; aiter refuses the inconsistent rank.
    assert _row_bound_kwargs(_TakesMaxTokens(), 400, 8192) == {"max_tokens": 300}


@pytest.mark.parametrize("counts", [[7], [480], None])
def test_counts_of_this_rank_alone_pass_no_row_bound(
    monkeypatch, no_prefill_cp, counts
):
    # A DP-local draft or a skipped MLP all-gather leaves each of the two DP ranks
    # its own count: 7 and 480 rows would plan the 256 and the 512 small-input
    # capacity of one call.
    monkeypatch.setattr(f"{_MEGA}.dp_gather_width", lambda: 2)
    monkeypatch.setattr(f"{_MEGA}.get_dp_global_num_tokens", lambda: counts)
    rows = counts[0] if counts else 7
    assert _row_bound_kwargs(_TakesMaxTokens(), rows, 8192) == {}
    # With one DP rank the same count is every rank's.
    monkeypatch.setattr(f"{_MEGA}.dp_gather_width", lambda: 1)
    assert _row_bound_kwargs(_TakesMaxTokens(), rows, 8192) == {"max_tokens": rows}


@pytest.mark.parametrize(
    "kwargs, small, large, fused",
    [
        ({}, 512, True, False),
        ({"max_tokens": 512}, 512, False, True),
        ({"max_tokens": 600}, 512, False, False),
        ({"max_tokens": 600}, 512, True, True),
    ],
)
def test_fused_route_detection(kwargs, small, large, fused):
    import sglang.srt.layers.moe.mega_moe_flydsl as mega

    op = SimpleNamespace(small_m_mtpr=small, large_m_available=large)
    assert mega._takes_fused_route(op, kwargs) is fused


@pytest.mark.parametrize("op, routed", [(_TakesMaxTokens, True), (_NoRowBound, False)])
def test_routed_aiter_builds_layer_slots_and_preloads(monkeypatch, op, routed):
    import sglang.srt.layers.moe.mega_moe_flydsl as mega

    built, preloaded = [], []

    class Op(op):
        def __init__(self, **kwargs):
            built.append(kwargs)

        def preload_aot_bundles(self):
            preloaded.append(self)

    backend = SimpleNamespace(op=Op)
    monkeypatch.setattr(mega, "_MEGA_MOE_INSTANCE", {})
    monkeypatch.setattr(mega, "_import_aiter_megamoe", lambda: backend)
    monkeypatch.setattr(mega, "_ensure_mori_shmem", lambda: None)
    monkeypatch.setattr(mega, "_ep_rank_world", lambda: (0, 4))
    monkeypatch.setattr(mega, "_capacities", lambda: (8192,))
    monkeypatch.setattr(mega, "get_is_capture_mode", lambda: True)
    layer = SimpleNamespace(
        _mega_w1=None, _mega_w1_scale=None, _mega_w2=None, _mega_w2_scale=None
    )
    mega._get_or_build_mega_moe(
        layer,
        model_dim=_FLASH[0],
        inter_dim=_FLASH[1],
        experts=_FLASH[2],
        topk=6,
        quant="a8w4",
        swiglu_limit=0.0,
        mtpr=8192,
        num_layers=43,
    )
    assert built[0].get("routed") == (True if routed else None)
    assert built[0].get("large_m_state_slots") == (43 + 1 if routed else None)
    # The small-input capacities are aiter's to choose.
    assert "small_m_mtprs" not in built[0]
    # Every built instance loads all its routes' kernels before serving.
    assert len(preloaded) == len(built) == 1


def test_fused_route_does_not_overlap_the_shared_experts(monkeypatch):
    import sglang.srt.layers.moe.mega_moe_flydsl as mega

    monkeypatch.setattr(mega, "get_is_capture_mode", lambda: True)
    monkeypatch.setattr(mega.envs.SGLANG_AITER_MEGA_RANK_SYNC, "get", lambda: False)
    moe = SimpleNamespace(alt_stream=object(), num_fused_shared_experts=0)
    for fused in (True, False):
        assert (
            mega._should_overlap_shared_and_routed(moe, 32, fused_route=fused)
            is not fused
        )


@pytest.mark.parametrize("counts, fused", [([300, 0], True), ([600, 0], False)])
def test_overlap_follows_the_route_of_the_plan_the_call_runs(
    monkeypatch, no_prefill_cp, counts, fused
):
    import sglang.srt.layers.moe.mega_moe_flydsl as mega

    class Op(_TakesMaxTokens):
        small_m_mtpr = 512
        large_m_available = False

    op, seen = Op(), {}

    def should_overlap(moe, num_tokens, *, fused_route):
        seen["fused_route"] = fused_route
        return False

    def run(moe, hidden_states, forward_batch, input_ids_global, plan):
        seen["plan"] = plan
        return hidden_states

    monkeypatch.setattr(mega, "get_dp_global_num_tokens", lambda: counts)
    monkeypatch.setattr(mega, "_select_mtpr", lambda forward_batch: 8192)
    monkeypatch.setattr(mega, "_get_or_build_mega_moe", lambda *a, **k: op)
    monkeypatch.setattr(mega, "_should_overlap_shared_and_routed", should_overlap)
    monkeypatch.setattr(mega, "_run_mega_routed", run)
    moe = _flash_moe(
        _forward_shared_experts=lambda hidden_states: None,
    )
    mega.forward_mega_moe(moe, torch.zeros(4, _FLASH[0]))
    assert seen["fused_route"] is fused
    assert seen["plan"] == (op, 8192, {"max_tokens": counts[0]})


@pytest.mark.parametrize(
    "a2a_backend, in_mega, recorder, remap, gate_masked, padded",
    [
        # MegaMoE drops the out-of-range id 8; a gate that wrote it leaves nothing.
        (MoeA2ABackend.MEGAMOE, True, None, False, False, "dropped"),
        (MoeA2ABackend.MEGAMOE, True, None, False, True, "kept"),
        # A pass the recorder skips (decode under the prefill-only recorder), on
        # gfx950 with aiter; elsewhere a recorder keeps the in-range ids as on main.
        (MoeA2ABackend.MEGAMOE, True, "skips", False, False, "dropped"),
        (MoeA2ABackend.MEGAMOE, True, "skips_off_gfx950", False, False, "zeroed"),
        # A remap table, the recorder or another consumer needs in-range ids.
        (MoeA2ABackend.MEGAMOE, True, "records", False, False, "zeroed"),
        (MoeA2ABackend.MEGAMOE, True, None, True, False, "zeroed"),
        (MoeA2ABackend.NONE, True, None, False, False, "zeroed"),
        # A megamoe-backend layer falling back to the fused MoE.
        (MoeA2ABackend.MEGAMOE, False, None, False, False, "zeroed"),
    ],
)
def test_hip_megamoe_padded_rows_leave_topk_with_a_dropped_id(
    monkeypatch, a2a_backend, in_mega, recorder, remap, gate_masked, padded
):
    monkeypatch.setattr(topk_module, "_is_cuda", False)
    monkeypatch.setattr(topk_module, "_is_hip", True)
    monkeypatch.setattr(topk_module, "_is_gfx1250", False)
    monkeypatch.setattr(topk_module, "_skip_hip_pad_mask", False)
    monkeypatch.setattr(topk_module, "_is_gfx95", recorder == "skips")
    monkeypatch.setattr(topk_module, "_use_aiter", recorder == "skips")
    monkeypatch.setattr(topk_module, "is_expert_remapping_enabled", lambda: remap)
    monkeypatch.setattr(topk_module, "topk_ids_logical_to_physical", lambda ids, _: ids)
    recording = recorder == "records"
    monkeypatch.setattr(
        topk_module,
        "get_global_expert_distribution_recorder",
        lambda: SimpleNamespace(is_recording_current_pass=lambda: recording),
    )
    config = get_context().override_server_args(
        expert_distribution_recorder_mode=None if recorder is None else "stat"
    )
    config.install()
    ids = torch.tensor([[3, 1], [2, 5], [7, 6]], dtype=torch.int32)
    weights = torch.tensor([[0.6, 0.4], [0.7, 0.3], [0.9, 0.1]])
    try:
        with (
            get_flags().moe.override(a2a_backend=a2a_backend),
            topk_module.megamoe_routing() if in_mega else nullcontext(),
        ):
            out_ids, out_weights, _ = topk_module._post_process_topk_ids(
                ids.clone(),
                weights.clone(),
                topk_config=TopKConfig(top_k=2),
                router_logits=torch.zeros(3, 8),
                layer_id=0,
                num_token_non_padded=torch.tensor(1),
                padded_rows_masked=gate_masked,
            )
    finally:
        config.restore()
    assert out_ids[:1].tolist() == ids[:1].tolist()
    torch.testing.assert_close(out_weights[:1], weights[:1])
    if padded == "zeroed":
        assert out_ids[1:].tolist() == [[0, 0], [0, 0]]
        assert not out_weights[1:].any()
        return
    expected_ids = [[8, 8], [8, 8]] if padded == "dropped" else ids[1:].tolist()
    assert out_ids[1:].tolist() == expected_ids
    torch.testing.assert_close(out_weights[1:], weights[1:])


def test_static_eplb_fallback_masks_padded_rows_after_the_remap(monkeypatch):
    # The dropped id lies past the map: filling it before the remap would index out of range.
    monkeypatch.setattr(topk_module, "_is_cuda", False)
    monkeypatch.setattr(topk_module, "_is_hip", True)
    monkeypatch.setattr(topk_module, "_is_gfx1250", False)
    monkeypatch.setattr(topk_module, "_is_gfx95", True)
    monkeypatch.setattr(topk_module, "_use_aiter", True)
    config = get_context().override_server_args(
        ep_dispatch_algorithm="static",
        init_expert_location="map.pt",
        enable_eplb=False,
        expert_distribution_recorder_mode=None,
    )
    # 8 logical experts on 10 physical slots.
    to_physical = torch.tensor([4, 9, 0, 6, 1, 8, 3, 5])
    info = ExpertLocationDispatchInfo(
        ep_dispatch_algorithm="static",
        partial_logical_to_rank_dispatch_physical_map=to_physical,
        partial_logical_to_all_physical_map=to_physical[:, None],
        partial_logical_to_all_physical_map_num_valid=torch.ones_like(to_physical),
        num_physical_experts=10,
    )
    config.install()
    try:
        with (
            get_flags().moe.override(a2a_backend=MoeA2ABackend.MEGAMOE),
            topk_module.megamoe_routing(),
        ):
            out_ids, _, _ = topk_module._post_process_topk_ids(
                torch.tensor([[3, 1], [2, 5], [7, 6]], dtype=torch.int32),
                torch.tensor([[0.6, 0.4], [0.7, 0.3], [0.9, 0.1]]),
                topk_config=TopKConfig(top_k=2),
                router_logits=torch.zeros(3, 8),
                layer_id=0,
                num_token_non_padded=torch.tensor(2),
                expert_location_dispatch_info=info,
            )
    finally:
        config.restore()
    assert out_ids.tolist() == [[6, 9], [0, 8], [10, 10]]


@pytest.mark.parametrize("recording", [False, True])
def test_dynamic_eplb_gate_maps_only_on_passes_the_recorder_skips(
    monkeypatch, recording
):
    # A recording pass needs the logical ids, so only the passes the recorder skips
    # (decode and verify under the MegaMoE prefill-only recorder) map in the gate.
    monkeypatch.setattr(topk_module, "_is_gfx95", True)
    monkeypatch.setattr(topk_module, "_use_aiter", True)
    monkeypatch.setattr(
        topk_module,
        "get_global_expert_distribution_recorder",
        lambda: SimpleNamespace(is_recording_current_pass=lambda: recording),
    )
    config = get_context().override_server_args(
        ep_dispatch_algorithm="static",
        enable_eplb=True,
        expert_distribution_recorder_mode="stat",
    )
    config.install()
    try:
        assert topk_module._router_gate_static_eplb_enabled() is not recording
    finally:
        config.restore()


@pytest.mark.parametrize(
    "routing_overridden, num_shared_topk_slots, gate_maps",
    [
        (False, 0, True),
        # Routing simulation rewrites the gate's ids with logical ones afterwards.
        (True, 0, False),
        # Fused shared slots size each rank by the dispatch info's physical count.
        (False, 1, False),
    ],
)
def test_static_eplb_gate_map_leaves_simulation_and_shared_slots_to_the_remap(
    monkeypatch, routing_overridden, num_shared_topk_slots, gate_maps
):
    monkeypatch.setattr(topk_module, "_is_gfx95", True)
    monkeypatch.setattr(topk_module, "_use_aiter", True)
    config = get_context().override_server_args(
        ep_dispatch_algorithm="static",
        init_expert_location="map.pt",
        enable_eplb=False,
        expert_distribution_recorder_mode=None,
    )
    to_physical = torch.tensor([4, 9, 0, 6, 1, 8, 3, 5])
    info = ExpertLocationDispatchInfo(
        ep_dispatch_algorithm="static",
        partial_logical_to_rank_dispatch_physical_map=to_physical,
        partial_logical_to_all_physical_map=to_physical[:, None],
        partial_logical_to_all_physical_map_num_valid=torch.ones_like(to_physical),
        num_physical_experts=10,
    )
    config.install()
    try:
        gate_map = topk_module._router_gate_static_eplb_map(
            info,
            routing_overridden=routing_overridden,
            num_shared_topk_slots=num_shared_topk_slots,
        )
    finally:
        config.restore()
    assert (gate_map is to_physical) is gate_maps


class _SortInput:
    pass


@pytest.mark.parametrize(
    "use_aiter, partials, padded_id",
    [
        # Neither the partials nor padded_id takes the gate to rocm_router_gate.
        (True, None, None),
        # The TP router's gate writes logical ids.
        (True, _SortInput(), None),
        (False, torch.zeros(1), 8),
    ],
)
def test_to_physical_map_off_rocm_router_gate_fails_loudly(
    monkeypatch, use_aiter, partials, padded_id
):
    monkeypatch.setattr(topk_module, "_use_aiter", use_aiter)
    monkeypatch.setattr(topk_module, "RouterSortInput", _SortInput, raising=False)
    with pytest.raises(AssertionError, match="only rocm_router_gate"):
        topk_module.biased_topk_jit_kernel_impl(
            hidden_states=torch.zeros(2, 4),
            gating_output=torch.zeros(2, 8),
            correction_bias=torch.zeros(8),
            topk=2,
            renormalize=True,
            scoring_func="sqrtsoftplus",
            router_logits_partials=partials,
            padded_id=padded_id,
            to_physical_map=torch.arange(8),
        )


def test_gfx1250_megamoe_keeps_in_range_padded_ids(monkeypatch):
    # MegaMoEGfx1250's dispatch has no dropped id.
    monkeypatch.setattr(topk_module, "_is_hip", True)
    monkeypatch.setattr(topk_module, "_is_gfx1250", True)
    with (
        get_flags().moe.override(a2a_backend=MoeA2ABackend.MEGAMOE),
        topk_module.megamoe_routing(),
    ):
        assert not topk_module.megamoe_topk_masks_padded_rows(TopKConfig(top_k=2))


@pytest.mark.parametrize(
    "is_hash, topk_masks, filled",
    [(False, True, False), (False, False, True), (True, True, True)],
)
def test_mega_routed_takes_the_decode_router_and_fills_only_unmasked_rows(
    monkeypatch, no_prefill_cp, is_hash, topk_masks, filled
):
    import sglang.srt.layers.moe.mega_moe_flydsl as mega

    partials = torch.zeros(2, 4, _FLASH[2])
    seen = {"fill": None}

    def forward_gate(moe, hidden_states, allocator, *, fused_gate):
        seen["fused_gate"] = fused_gate
        return torch.zeros(hidden_states.shape[0], _FLASH[2]), partials

    class Router:
        topk_config = TopKConfig(top_k=6)

        def __call__(self, hidden_states, router_logits, **kwargs):
            seen["topk_kwargs"] = kwargs
            seen["in_mega"] = topk_module._megamoe_routing_active.get()
            return SimpleNamespace(
                topk_ids=torch.zeros(4, 6, dtype=torch.int32),
                topk_weights=torch.ones(4, 6),
            )

        def routing_inputs(self):
            return torch.tensor(2), None

    class Op:
        small_m_mtpr = 512
        large_m_available = False

        def forward(self, x, wts, ids, *, slice_output=True, max_tokens=None):
            return x

    monkeypatch.setattr(mega, "forward_gate", forward_gate)
    monkeypatch.setattr(mega, "megamoe_topk_masks_padded_rows", lambda c: topk_masks)
    monkeypatch.setattr(
        mega, "_fill_padded_rows", lambda ids, n, value: seen.update(fill=value)
    )
    monkeypatch.setattr(mega, "get_dp_global_num_tokens", lambda: [4, 0])
    monkeypatch.setattr(mega, "_select_mtpr", lambda forward_batch: 512)
    monkeypatch.setattr(mega, "_get_or_build_mega_moe", lambda *a, **k: Op())
    monkeypatch.setattr(mega, "_swap_layer_weights", lambda op, layer: None)
    moe = _flash_moe(
        routed_scaling_factor=1.0,
        routed_scaling_factor_fused_in_topk=True,
        layer_id=0,
        is_nextn=False,
        is_hash=is_hash,
        gate=SimpleNamespace(e_score_correction_bias_vl=None),
        topk=Router(),
    )
    mega._run_mega_routed(moe, torch.zeros(4, _FLASH[0]), None, "ids")
    assert seen["fused_gate"]
    # The mark covers the routing call alone.
    assert seen["in_mega"] and not topk_module._megamoe_routing_active.get()
    assert seen["topk_kwargs"]["router_logits_partials"] is partials
    assert seen["fill"] == (_FLASH[2] if filled else None)


@pytest.mark.parametrize(
    "hip, gfx1250, expected",
    [
        (True, False, True),
        # MegaMoEGfx1250 plans no route from the DP counts.
        (True, True, False),
        (False, False, False),
    ],
)
def test_hip_megamoe_syncs_every_dp_count_under_dp_lm_head(
    monkeypatch, hip, gfx1250, expected
):
    """Without the full DP vector, each aiter MegaMoEv2 rank would pass its own row
    count as max_tokens and ranks would plan different routes."""
    from sglang.srt.layers import dp_attention

    parallel = SimpleNamespace(
        attn_dp_enabled=True,
        num_dp_ranks=4,
        moe_dense_tp_size=1,
        enable_dp_lm_head=True,
        tp_size=4,
        attn_tp_size=1,
        attn_cp_size=1,
        attn_dp_size=4,
        lm_head_vp_size=1,
    )
    monkeypatch.setattr(dp_attention, "_is_hip", hip)
    monkeypatch.setattr(dp_attention, "_is_gfx1250", gfx1250)
    monkeypatch.setattr(dp_attention, "get_parallel", lambda: parallel)
    monkeypatch.setattr(
        dp_attention,
        "get_exec",
        lambda: SimpleNamespace(moe=SimpleNamespace(elastic_ep_backend=None)),
    )
    assert (
        dp_attention.require_mlp_tp_gather(moe_a2a_backend=MoeA2ABackend.MEGAMOE)
        is expected
    )
    assert not dp_attention.require_mlp_tp_gather(moe_a2a_backend=MoeA2ABackend.DEEPEP)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
