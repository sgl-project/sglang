"""CPU regression tests for ERNIE-4.5-VL mixed-modal routed-expert capture."""

from types import SimpleNamespace
import importlib.util
from pathlib import Path

import torch

_HELPER_PATH = (
    Path(__file__).resolve().parents[4]
    / "python/sglang/srt/models/ernie45_moe_vl_capture.py"
)
_spec = importlib.util.spec_from_file_location("ernie45_moe_vl_capture", _HELPER_PATH)
_helper = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_helper)

scatter_mixed_routed_experts = _helper.scatter_mixed_routed_experts
suppress_routed_experts_capture = _helper.suppress_routed_experts_capture


def test_scatter_restores_original_token_positions():
    text_ids = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
    vision_ids = torch.tensor([[4, 5]], dtype=torch.int32)
    visual_rows = torch.tensor([False, False, True])

    captured = scatter_mixed_routed_experts(text_ids, vision_ids, visual_rows)

    assert torch.equal(
        captured, torch.tensor([[0, 1], [2, 3], [4, 5]], dtype=torch.int32)
    )


def test_scatter_handles_vision_rows_first():
    text_ids = torch.tensor([[0, 1]], dtype=torch.int32)
    vision_ids = torch.tensor([[2, 3], [4, 5]], dtype=torch.int32)
    visual_rows = torch.tensor([True, True, False])

    captured = scatter_mixed_routed_experts(text_ids, vision_ids, visual_rows)

    assert torch.equal(
        captured, torch.tensor([[2, 3], [4, 5], [0, 1]], dtype=torch.int32)
    )


def test_capture_suppression_restores_config():
    text_topk = SimpleNamespace(
        topk_config=SimpleNamespace(allow_routed_experts_capture=True)
    )
    vision_topk = SimpleNamespace(
        topk_config=SimpleNamespace(allow_routed_experts_capture=True)
    )

    with suppress_routed_experts_capture(text_topk, vision_topk):
        assert not text_topk.topk_config.allow_routed_experts_capture
        assert not vision_topk.topk_config.allow_routed_experts_capture

    assert text_topk.topk_config.allow_routed_experts_capture
    assert vision_topk.topk_config.allow_routed_experts_capture


def test_capture_suppression_restores_on_exception():
    topk = SimpleNamespace(
        topk_config=SimpleNamespace(allow_routed_experts_capture=True)
    )

    try:
        with suppress_routed_experts_capture(topk):
            raise RuntimeError('boom')
    except RuntimeError:
        pass

    assert topk.topk_config.allow_routed_experts_capture
