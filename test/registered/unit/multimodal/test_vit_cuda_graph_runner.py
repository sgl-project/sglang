import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

from sglang.srt.multimodal.vit_cuda_graph_runner import ViTCudaGraphRunner
from sglang.srt.runtime_context import get_parallel


class _Block:
    def forward(self, x):
        return x


def _runner(*, use_data_parallel: bool) -> ViTCudaGraphRunner:
    vit = SimpleNamespace(
        blocks=[_Block()],
        deepstack_visual_indexes=[],
        deepstack_merger_list=None,
        use_data_parallel=use_data_parallel,
    )
    return ViTCudaGraphRunner(vit)


def test_non_dp_vit_graph_capture_uses_tp_communication_capture():
    entered = []

    class Capture:
        def __enter__(self):
            entered.append(True)

        def __exit__(self, *args):
            return False

    group = SimpleNamespace(ca_comm=SimpleNamespace(capture=lambda: Capture()))
    runner = _runner(use_data_parallel=False)
    with get_parallel().override(tp_group=group):
        with runner._capture_context():
            pass
    assert entered == [True]


def test_qwen25_graph_key_matches_frame_and_window_boundaries():
    from sglang.srt.models.qwen2_5_vl import (
        Qwen2_5_VisionRotaryEmbedding,
        Qwen2_5_VisionTransformer,
    )

    class Tower(Qwen2_5_VisionTransformer):
        device = torch.device("cpu")
        dtype = torch.float32

        def __init__(self):
            torch.nn.Module.__init__(self)
            self.patch_embed = torch.nn.Identity()
            self.rotary_pos_emb = Qwen2_5_VisionRotaryEmbedding(4)
            self.spatial_merge_size = self.patch_size = 2
            self.spatial_merge_unit = 4
            self.window_size = 8
            self.enable_cg = True
            self.cuda_graph_runner = SimpleNamespace(run=lambda **kwargs: kwargs)

    x = torch.arange(40, dtype=torch.float32).view(-1, 1)
    args = Tower()(x, torch.tensor([[1, 4, 6], [2, 2, 4]]))
    full, window = args["attention_layout_key"]
    assert full == tuple(args["cu_seqlens"].tolist()) == (0, 0, 24, 32, 40)
    assert window == tuple(args["cu_window_seqlens"].tolist()) == (0, 16, 24, 32, 40)
    blocks = args["x"].view(-1, 4)[args["output_indices"]]
    assert torch.equal(blocks.view_as(x), x)


def test_vit_graph_keeps_rotary_workspace_address_after_growth():
    runner = _runner(use_data_parallel=True)
    runner.vit.device = torch.device("cpu")
    runner.vit.dtype = torch.float32

    small = runner._get_sin_cos_ws("small", seq_len=4, head_dim=2)
    small_address = small[0].data_ptr()
    runner._get_sin_cos_ws("large", seq_len=16, head_dim=2)

    assert runner._get_sin_cos_ws("small", seq_len=4, head_dim=2)[0].data_ptr() == (
        small_address
    )
    assert len(runner._retired_sin_cos_ws) == 1


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
