# SPDX-License-Identifier: Apache-2.0
"""Unit tests for SM90 FlashInfer MegaMoE integration with SGLang and EvenMoE."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

import importlib.util
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch


def test_moe_hook_admits_sm90_fp8_block_128():
    from sglang.srt.arg_groups import moe_hook

    fake_cfg = SimpleNamespace(
        hf_config=SimpleNamespace(architectures=["Glm4MoeForCausalLM"]),
        hf_quant_config={"weight_block_size": [128, 128]},
        is_fp4_experts=False,
        nvfp4_moe_meta=None,
    )
    fake_view = SimpleNamespace(quantization="fp8")

    with (
        patch.object(moe_hook, "model_config_of", return_value=fake_cfg),
        patch.object(moe_hook, "resolved_view", return_value=fake_view),
        patch.object(moe_hook, "is_sm90_supported", return_value=True),
    ):
        # Should not raise on SM90 with FP8 128x128 block-scale weights.
        moe_hook.validate_flashinfer_megamoe_model(SimpleNamespace())

    # Standard per-tensor FP8 (no 128x128 block scale) must still be rejected.
    bad_cfg = SimpleNamespace(
        hf_config=SimpleNamespace(architectures=["Glm4MoeForCausalLM"]),
        hf_quant_config={},
        is_fp4_experts=False,
        nvfp4_moe_meta=None,
    )
    with (
        patch.object(moe_hook, "model_config_of", return_value=bad_cfg),
        patch.object(moe_hook, "resolved_view", return_value=fake_view),
        patch.object(moe_hook, "is_sm90_supported", return_value=True),
        pytest.raises(ValueError, match="Standard FP8 MoE checkpoints"),
    ):
        moe_hook.validate_flashinfer_megamoe_model(SimpleNamespace())


@pytest.mark.skipif(
    importlib.util.find_spec("evenmoe") is None, reason="evenmoe is not installed"
)
def test_layer_refresh_uses_sm90_megamoe_fast_path():
    from sglang.srt.eplb.layer_refresh import LayerPlacementRefresher

    fake_mega = MagicMock()
    fake_mega.expert_slots = object()
    fake_module = SimpleNamespace(layer_id=3, _flashinfer_megamoe_layer=fake_mega)
    fake_model = SimpleNamespace(
        modules=lambda: [fake_module],
        routed_experts_weights_of_layer={3: object()},
    )
    fake_updater = MagicMock()
    fake_live_meta = MagicMock()
    fake_live_meta.num_logical_experts = 256
    fake_live_meta.ep_size = 8

    refresher = LayerPlacementRefresher.__new__(LayerPlacementRefresher)
    refresher._get_model = lambda: fake_model
    refresher._get_expert_location_updater = lambda: fake_updater
    refresher._moe_load_balancer = MagicMock()
    refresher._moe_load_balancer.plan_layer_placement.return_value = SimpleNamespace()
    refresher._should_refresh_layer = lambda layer_id: True

    p2l = torch.arange(288, dtype=torch.int32).unsqueeze(0)
    fake_maps = SimpleNamespace(
        physical_to_logical_map=p2l,
        logical_to_all_physical_map=torch.zeros((1, 256, 2), dtype=torch.int32),
        routing_metadata=None,
    )

    with (
        patch(
            "sglang.srt.eplb.layer_refresh.get_global_expert_location_metadata",
            return_value=fake_live_meta,
        ),
        patch(
            "sglang.srt.eplb.layer_refresh.ExpertLocationMetadata._init_raw",
            return_value="layer_meta",
        ),
        patch(
            "evenmoe.adapters.sglang.count_logical_experts",
            return_value=torch.zeros(256, dtype=torch.int32),
        ),
        patch("evenmoe.adapters.sglang.to_placement_request", return_value="req"),
        patch("evenmoe.adapters.sglang.to_sglang_maps", return_value=fake_maps),
        patch("evenmoe.adapters.sglang.commit_placement") as mock_commit,
        patch("sglang.srt.eplb.layer_refresh.get_context", return_value="ctx"),
    ):
        refresher.refresh_layer(3, torch.zeros((4, 8), dtype=torch.int32))

    fake_mega.update_slot_placement.assert_called_once()
    assert torch.equal(fake_mega.update_slot_placement.call_args[0][0], p2l[0])
    fake_live_meta.update.assert_called_once_with("layer_meta", update_layer_ids=[3])
    fake_updater.update_layer.assert_not_called()
    mock_commit.assert_called_once_with(refresher._moe_load_balancer, "ctx", [3])


def test_make_sm90_megamoe_tensors():
    from sglang.srt.layers.moe.flashinfer_megamoe_sm90 import make_sm90_megamoe_tensors

    h = torch.zeros((4, 128), dtype=torch.bfloat16)
    ids = torch.zeros((4, 8), dtype=torch.int32)
    w = torch.ones((4, 8), dtype=torch.float32)
    t = make_sm90_megamoe_tensors(h, ids, w)
    assert t.hidden_states is h
    assert t.topk_ids is ids
    assert t.topk_weights is w


class _FakeExpertSlots:
    def __init__(self, buf, *, num_experts, num_redundant_slots, weight_tile_bytes):
        self.buf = buf
        self.num_experts = num_experts
        self.num_redundant_slots = num_redundant_slots
        self.weight_tile_bytes = weight_tile_bytes
        slots_per_rank = num_experts // 8 + num_redundant_slots
        self.l1_weights = torch.zeros((slots_per_rank, 1, weight_tile_bytes), dtype=torch.uint8)
        self.l2_weights = torch.zeros((slots_per_rank, 1, weight_tile_bytes), dtype=torch.uint8)
        self.l1_global_scales = torch.ones(slots_per_rank, dtype=torch.float32)
        self.l2_global_scales = torch.ones(slots_per_rank, dtype=torch.float32)
        self.resident_calls = []
        self.placement_calls = []

    def set_resident_weights(self, w1, w2, g1, g2):
        h = w1.shape[0]
        self.l1_weights[:h].copy_(w1)
        self.l2_weights[:h].copy_(w2)
        self.l1_global_scales[:h].copy_(g1)
        self.l2_global_scales[:h].copy_(g2)
        self.resident_calls.append(h)

    def update_slot_placement(self, placement):
        self.placement_calls.append(placement.clone())


def _build_fake_layer(*, local_e, top_k, num_fused_shared, layer_id=0):
    w1 = torch.arange(local_e * 16, dtype=torch.uint8).reshape(local_e, 1, 16)
    w2 = (w1 + 1).to(torch.uint8)
    return SimpleNamespace(
        layer_id=layer_id,
        top_k=top_k,
        num_fused_shared_experts=num_fused_shared,
        moe_runner_config=SimpleNamespace(top_k=top_k),
        _sm90_fi_megamoe_w1=w1,
        _sm90_fi_megamoe_w2=w2,
        _sm90_fi_megamoe_g1=torch.full((local_e,), 2.0, dtype=torch.float32),
        _sm90_fi_megamoe_g2=torch.full((local_e,), 3.0, dtype=torch.float32),
        _sm90_fi_megamoe_hidden=128,
        _sm90_fi_megamoe_intermediate=128,
        _flashinfer_megamoe_layer=None,
        _flashinfer_megamoe_forward=None,
    )


def test_waterfill_only_keeps_topk_and_skips_eplb_slots():
    from sglang.srt.layers.moe import flashinfer_megamoe_sm90 as sm90

    # EP8, E=256 logical routed + 1 fused shared/rank (local_e=33, total=264),
    # top_k=9 already includes the fused shared expert.
    layer = _build_fake_layer(local_e=33, top_k=9, num_fused_shared=1)
    meta = SimpleNamespace(
        num_logical_experts=256,
        physical_to_logical_map=torch.arange(256, dtype=torch.int32).unsqueeze(0),
    )
    fake_parallel = SimpleNamespace(
        moe_ep_group=SimpleNamespace(device_group="ep8"), nnodes=1
    )

    with (
        patch("sglang.srt.runtime_context.get_parallel", return_value=fake_parallel),
        patch(
            "sglang.srt.eplb.expert_location.get_global_expert_location_metadata",
            return_value=meta,
        ),
        patch(
            "sglang.srt.layers.moe.flashinfer_megamoe._resolve_max_tokens_per_rank",
            return_value=64,
        ),
        patch.object(sm90.dist, "get_world_size", return_value=8),
        patch.object(sm90.dist, "get_rank", return_value=0),
        patch.object(sm90, "_get_sm90_symm_buffer", return_value="buf") as mock_buf,
    ):
        mega = sm90.ensure_sm90_moe_layer_for_flashinfer_megamoe(layer)

    assert mega.num_topk == 9
    assert mega.num_experts == 264
    assert mega.num_redundant_routed_slots == 0
    assert mega.expert_slots is None
    assert mock_buf.call_args.kwargs["num_topk"] == 9
    assert mock_buf.call_args.kwargs["num_experts"] == 264
    assert mock_buf.call_args.kwargs["has_eplb"] is False


def test_ultraep_plus_waterfill_shapes_and_placement():
    import sys

    from sglang.srt.layers.moe import flashinfer_megamoe_sm90 as sm90

    # EP8, E=256 logical routed + 4 redundant/rank (288 routed physical)
    # + 1 fused shared/rank (37 local, 296 total physical), top_k=9.
    layer = _build_fake_layer(local_e=37, top_k=9, num_fused_shared=1)
    p2l_routed = torch.zeros((8, 36), dtype=torch.int32)
    for r in range(8):
        p2l_routed[r, :32] = torch.arange(r * 32, (r + 1) * 32, dtype=torch.int32)
        p2l_routed[r, 32:36] = torch.tensor(
            [((r + 1) % 8) * 32 + s for s in range(4)], dtype=torch.int32
        )
    p2l_flat = p2l_routed.reshape(-1)  # 288 entries (EvenMoE / SGLang routed map)
    meta = SimpleNamespace(
        num_logical_experts=256,
        physical_to_logical_map=p2l_flat.unsqueeze(0),
    )
    fake_parallel = SimpleNamespace(
        moe_ep_group=SimpleNamespace(device_group="ep8"), nnodes=1
    )
    fake_fi_megamoe = SimpleNamespace(MegaMoEExpertSlots=_FakeExpertSlots)

    with (
        patch.dict(sys.modules, {"flashinfer": SimpleNamespace(megamoe=fake_fi_megamoe), "flashinfer.megamoe": fake_fi_megamoe}),
        patch("sglang.srt.runtime_context.get_parallel", return_value=fake_parallel),
        patch(
            "sglang.srt.eplb.expert_location.get_global_expert_location_metadata",
            return_value=meta,
        ),
        patch(
            "sglang.srt.layers.moe.flashinfer_megamoe._resolve_max_tokens_per_rank",
            return_value=64,
        ),
        patch.object(sm90.dist, "get_world_size", return_value=8),
        patch.object(sm90.dist, "get_rank", return_value=0),
        patch.object(sm90.dist, "barrier"),
        patch.object(sm90, "_get_sm90_symm_buffer", return_value="buf") as mock_buf,
    ):
        mega = sm90.ensure_sm90_moe_layer_for_flashinfer_megamoe(layer)

        assert mega.num_topk == 9
        assert mega.num_experts == 296
        assert mega.num_local_routed == 36
        assert mega.num_redundant_routed_slots == 4
        assert mock_buf.call_args.kwargs["num_topk"] == 9
        assert mock_buf.call_args.kwargs["num_experts"] == 296
        assert mock_buf.call_args.kwargs["has_eplb"] is True

        slots = mega.expert_slots
        assert slots is not None
        assert slots.num_experts == 256
        assert slots.num_redundant_slots == 5  # 4 routed redundant + 1 fixed shared
        assert slots.resident_calls == [32]
        # Trailing shared expert slot (index 36) must hold the shared expert weights/scales.
        assert torch.equal(slots.l1_weights[36], layer._sm90_fi_megamoe_w1[36])
        assert torch.equal(slots.l2_weights[36], layer._sm90_fi_megamoe_w2[36])
        assert float(slots.l1_global_scales[36]) == 2.0
        assert float(slots.l2_global_scales[36]) == 3.0

        # Initial placement (288 entries) extracted into [8, 5] with trailing -1 column.
        assert len(slots.placement_calls) == 1
        sent0 = slots.placement_calls[0]
        assert tuple(sent0.shape) == (8, 5)
        assert torch.equal(sent0[:, :4], p2l_routed[:, 32:36])
        assert (sent0[:, 4] == -1).all()

        # Subsequent LayerPlacementRefresher update with shifted 288-entry map works identically.
        p2l_next = p2l_routed.clone()
        p2l_next[:, 32:36] = (p2l_next[:, 32:36] + 4) % 256
        mega.update_slot_placement(p2l_next.reshape(-1))
        assert len(slots.placement_calls) == 2
        sent1 = slots.placement_calls[1]
        assert tuple(sent1.shape) == (8, 5)
        assert torch.equal(sent1[:, :4], p2l_next[:, 32:36])
        assert (sent1[:, 4] == -1).all()
