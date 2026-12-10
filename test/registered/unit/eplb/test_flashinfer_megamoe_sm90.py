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
