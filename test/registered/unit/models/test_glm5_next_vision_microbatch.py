from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from sglang.srt.configs.glm5_next import Glm5NextVisionConfig
from sglang.srt.environ import envs
from sglang.srt.managers.req_types import MultimodalDataItem
from sglang.srt.models import glm5_next
from sglang.srt.models.glm_ocr import GlmOcrVisionModel
from sglang.srt.multimodal.modality import Modality
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


_G0 = [[2, 2, 4], [1, 2, 2], [1, 4, 4]]


def _video_item(feat, grid, **extra):
    data = {"video_grid_thw": torch.tensor([grid]), **extra}
    return MultimodalDataItem(
        modality=Modality.VIDEO, feature=feat, model_specific_data=data
    )


@pytest.mark.parametrize(
    "budget, expected_grids",
    [
        (0, [_G0]),
        (36, [_G0]),
        (20, [[[1, 2, 4], [1, 2, 4], [1, 2, 2]], [[1, 4, 4]]]),
        (12, [[[1, 2, 4]], [[1, 2, 4], [1, 2, 2]], [[1, 4, 4]]]),
    ],
)
def test_microbatches_follow_attention_segments(monkeypatch, budget, expected_grids):
    tower = object.__new__(glm5_next.Glm5NextVisionModel)
    nn.Module.__init__(tower)
    tower.max_patches_per_batch, tower.spatial_merge_size = budget, 2
    grids, pixels, calls = torch.tensor(_G0), torch.arange(72).reshape(36, 2), []

    def record(self, batch, grid):
        assert batch.shape[0] == grid.prod(dim=1).sum()
        calls.append((batch.clone(), grid.tolist()))
        return batch[::4].clone()

    monkeypatch.setattr(GlmOcrVisionModel, "forward", record)
    torch.testing.assert_close(tower(pixels, grids), pixels[::4])
    assert [g for _, g in calls] == expected_grids
    torch.testing.assert_close(torch.cat([b for b, _ in calls]), pixels)


def test_random_vision_tower_matches_full_forward():
    cfg = Glm5NextVisionConfig(
        **dict(depth=2, hidden_size=32, num_heads=2, intermediate_size=48),
        **dict(out_hidden_size=32, patch_size=2, temporal_patch_size=2),
        **dict(spatial_merge_size=2, in_channels=3, attention_bias=True),
        swiglu_limit=7.0,
    )
    grids = torch.tensor(_G0)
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
        tower = glm5_next.Glm5NextVisionModel(cfg).float().eval()
        for p in tower.parameters():
            p.normal_(std=0.2)
        pixels = torch.randn(36, 24)
        whole = GlmOcrVisionModel.forward(tower, pixels, grids)
        chunked = tower(pixels, grids)

    assert whole.shape == chunked.shape == (9, cfg.out_hidden_size)
    assert torch.allclose(whole, chunked, rtol=1e-5, atol=1e-6)


def test_get_video_feature_presharded_and_tower_dtype_flat_grid(monkeypatch):
    get_feat, ns = (
        glm5_next.Glm5NextForConditionalGeneration.get_video_feature,
        SimpleNamespace,
    )

    # Presharded DP video requires a single item and delegates to presharded gather.
    dp_model = ns(visual=ns(dtype=torch.float32), use_data_parallel=True)
    feats = torch.arange(32, dtype=torch.float32).reshape(16, 2)
    meta = {"n_units": 3, "gpu_sample_counts": [2, 1]}
    dp_item = _video_item(feats, [2, 2, 4], dp_decode_sharded=True, dp_meta=meta)
    gather = Mock()
    monkeypatch.setattr(glm5_next, "run_dp_presharded_mrope_vision_model", gather)
    assert get_feat(dp_model, [dp_item]) is gather.return_value
    gather.assert_called_once_with(
        dp_model.visual, feats, [[1, 2, 4]] * 2, [[1, 2, 4]] * 3, [2, 1]
    )
    with pytest.raises(ValueError, match="requires one video item"):
        get_feat(dp_model, [dp_item, dp_item])
    assert gather.call_count == 1

    # Split FP32 slices pack into tower dtype (bf16) without FP32 cat or grid repeat().
    seen = []

    def visual_fn(p, grid_thw):
        seen.append((p, grid_thw))
        return p[::4]

    visual = Mock(dtype=torch.bfloat16, side_effect=visual_fn)
    model = ns(visual=visual, use_data_parallel=False)
    xs = torch.arange(64, dtype=torch.float32).reshape(4, 8, 2)
    items = [_video_item(x, [1, 2, 4]) for x in xs]
    exp, real_cat = xs.reshape(-1, 2).to(torch.bfloat16), torch.cat

    def no_fp32_cat(tensors, *a, **kw):
        assert not any(t.dtype == torch.float32 for t in tensors)
        return real_cat(tensors, *a, **kw)

    def no_repeat(*_a, **_kw):
        raise AssertionError("flat split-video grid must not call repeat()")

    monkeypatch.setattr(torch, "cat", no_fp32_cat)
    monkeypatch.setattr(torch.Tensor, "repeat", no_repeat)
    out = get_feat(model, items)
    pixels, grid = seen[0]
    assert pixels.dtype == torch.bfloat16 and torch.equal(pixels, exp)
    assert grid.tolist() == [[1, 2, 4]] * 4 and torch.equal(out, exp[::4])

    # Unsplit t > 1 video passes feature through and flattens grid without repeat().
    unsplit = _video_item(feats, [2, 2, 4])
    seen.clear()
    get_feat(model, [unsplit])
    assert seen[0][0] is unsplit.feature and seen[0][1].tolist() == [[1, 2, 4]] * 2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
