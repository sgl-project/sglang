from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from sglang.srt.configs.glm5_next import Glm5NextVisionConfig
from sglang.srt.environ import envs
from sglang.srt.managers.req_types import MultimodalDataItem
from sglang.srt.models import glm5_next
from sglang.srt.models.glm5_next import (
    Glm5NextForConditionalGeneration,
    Glm5NextVisionModel,
)
from sglang.srt.models.glm_ocr import GlmOcrVisionModel
from sglang.srt.multimodal.modality import Modality
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


@pytest.mark.parametrize(
    "budget, expected_grids",
    [
        (0, [[[2, 2, 4], [1, 2, 2], [1, 4, 4]]]),
        (36, [[[2, 2, 4], [1, 2, 2], [1, 4, 4]]]),
        (20, [[[1, 2, 4], [1, 2, 4], [1, 2, 2]], [[1, 4, 4]]]),
        (12, [[[1, 2, 4]], [[1, 2, 4], [1, 2, 2]], [[1, 4, 4]]]),
    ],
)
def test_microbatches_follow_attention_segments(monkeypatch, budget, expected_grids):
    tower = Glm5NextVisionModel.__new__(Glm5NextVisionModel)
    nn.Module.__init__(tower)
    tower.max_patches_per_batch = budget
    tower.spatial_merge_size = 2
    grids = torch.tensor([[2, 2, 4], [1, 2, 2], [1, 4, 4]])
    pixels = torch.arange(72).reshape(36, 2)
    calls = []

    def record(self, batch, grid):
        assert batch.shape[0] == grid.prod(dim=1).sum()
        calls.append((batch.clone(), grid.tolist()))
        return batch[::4].clone()

    monkeypatch.setattr(GlmOcrVisionModel, "forward", record)
    torch.testing.assert_close(tower(pixels, grids), pixels[::4])
    assert [grid for _, grid in calls] == expected_grids
    torch.testing.assert_close(torch.cat([batch for batch, _ in calls]), pixels)


def test_default_vision_patch_budget():
    assert envs.SGLANG_GLM5_NEXT_VISION_MAX_PATCHES.default == 131072


def test_random_vision_tower_matches_full_forward():
    config = Glm5NextVisionConfig(
        depth=2,
        hidden_size=32,
        num_heads=2,
        intermediate_size=48,
        out_hidden_size=32,
        patch_size=2,
        temporal_patch_size=2,
        spatial_merge_size=2,
        in_channels=3,
        attention_bias=True,
        swiglu_limit=7.0,
    )
    grids = torch.tensor([[2, 2, 4], [1, 2, 2], [1, 4, 4]])
    with (
        get_context().override_server_args(tp_size=1, mm_attention_backend="sdpa"),
        get_parallel().override(
            attn_tp_rank=0, attn_tp_size=1, tp_rank=0, tp_size=1, tp_group=None
        ),
        torch.random.fork_rng(devices=[]),
        torch.inference_mode(),
        torch.compiler.set_stance("force_eager"),
        envs.SGLANG_GLM5_NEXT_VISION_MAX_PATCHES.override(12),
    ):
        torch.manual_seed(289)
        tower = Glm5NextVisionModel(config).float().eval()
        for param in tower.parameters():
            param.normal_(std=0.2)
        pixels = torch.randn(36, 24)
        whole = GlmOcrVisionModel.forward(tower, pixels, grids)
        chunked = tower(pixels, grids)

    assert whole.shape == chunked.shape == (9, config.out_hidden_size)
    assert torch.allclose(whole, chunked, rtol=1e-5, atol=1e-6)


def test_presharded_video_keeps_single_item_gather(monkeypatch):
    model = SimpleNamespace(
        visual=SimpleNamespace(dtype=torch.float32), use_data_parallel=True
    )
    features = torch.arange(32, dtype=torch.float32).reshape(16, 2)
    item = MultimodalDataItem(
        modality=Modality.VIDEO,
        feature=features,
        model_specific_data={
            "video_grid_thw": torch.tensor([[2, 2, 4]]),
            "dp_decode_sharded": True,
            "dp_meta": {"n_units": 3, "gpu_sample_counts": [2, 1]},
        },
    )
    gather = Mock()
    monkeypatch.setattr(glm5_next, "run_dp_presharded_mrope_vision_model", gather)
    get_features = Glm5NextForConditionalGeneration.get_video_feature
    assert get_features(model, [item]) is gather.return_value
    gather.assert_called_once_with(
        model.visual, features, [[1, 2, 4]] * 2, [[1, 2, 4]] * 3, [2, 1]
    )
    with pytest.raises(ValueError, match="requires one video item"):
        get_features(model, [item, item])
    assert gather.call_count == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
