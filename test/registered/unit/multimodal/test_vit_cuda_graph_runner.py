import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

from sglang.srt.environ import envs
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

    small = runner._get_sin_cos_ws("small", seq_len=4, head_dim=2, dtype=torch.float32)
    small_address = small[0].data_ptr()
    runner._get_sin_cos_ws("large", seq_len=16, head_dim=2, dtype=torch.float32)

    assert runner._get_sin_cos_ws("small", seq_len=4, head_dim=2, dtype=torch.float32)[
        0
    ].data_ptr() == (small_address)
    assert len(runner._retired_sin_cos_ws) == 1


def test_vit_graph_rotary_workspace_keeps_the_model_cos_sin_dtype():
    """The graph must rotate with the cos/sin values eager mode uses: fp32
    rotary inputs must not be rounded to the ViT dtype on their way in."""
    runner = _runner(use_data_parallel=True)
    runner.vit.device = torch.device("cpu")
    runner.vit.dtype = torch.bfloat16
    runner.block_input["key"] = torch.empty(4, 1, 2, dtype=torch.bfloat16)
    runner.block_output["key"] = torch.empty(4, 1, 2, dtype=torch.bfloat16)
    runner.block_graphs["key"] = SimpleNamespace(replay=lambda: None)
    # 1 + 2**-10 is not representable in bf16.
    cos = torch.full((4, 2), 1 + 2**-10, dtype=torch.float32)
    sin = torch.full((4, 2), 2**-10, dtype=torch.float32)

    runner.replay(
        graph_key="key",
        x_3d=torch.ones(4, 1, 2, dtype=torch.bfloat16),
        rotary_pos_emb_cos=cos,
        rotary_pos_emb_sin=sin,
    )

    used_cos, used_sin = runner._sin_cos_ws_by_graph["key"]
    assert torch.equal(used_cos, cos) and torch.equal(used_sin, sin)


class _RecordingBlock:
    attn = SimpleNamespace(
        qkv_backend_name="fa3",
        num_attention_heads_per_partition=1,
        head_size=2,
    )

    def __init__(self):
        self.cu_seqlens_calls = []

    def forward(self, x, cu_seqlens, rotary_pos_emb_cos, rotary_pos_emb_sin, output_ws):
        self.cu_seqlens_calls.append(cu_seqlens)
        return x + 1

    __call__ = forward


def test_vit_graph_past_capacity_runs_new_layouts_without_capturing():
    """Past the capacity a new layout must neither capture nor allocate per-key
    buffers, and runs the blocks with the arguments a graph would use; a captured
    layout still replays."""
    block = _RecordingBlock()
    vit = SimpleNamespace(
        blocks=[block],
        merger=lambda y: y * 2,
        device=torch.device("cpu"),
        dtype=torch.float32,
        use_data_parallel=True,
    )
    with envs.SGLANG_VIT_CUDA_GRAPH_CACHE_CAPACITY.override(1):
        runner = ViTCudaGraphRunner(vit)
    runner.create_graph = lambda **kwargs: pytest.fail("captured past capacity")
    key = runner._get_graph_key(torch.empty(6, 1, 2), torch.tensor([0, 2, 6]), None)
    runner.block_input[key] = torch.empty(6, 1, 2)
    runner.block_output[key] = torch.full((6, 1, 2), 7.0)
    runner.block_graphs[key] = SimpleNamespace(replay=lambda: None)

    def run(cu_seqlens):
        return runner.run(
            x=torch.zeros(6, 2),
            cu_seqlens=torch.tensor(cu_seqlens, dtype=torch.int32),
            cu_window_seqlens=None,
            position_embeddings=None,
            rotary_pos_emb_cos=torch.ones(6, 2),
            rotary_pos_emb_sin=torch.zeros(6, 2),
        )

    assert torch.equal(run([0, 4, 6]), torch.full((6, 1, 2), 2.0))
    assert list(runner.block_graphs) == list(runner.block_input) == [key]
    assert not runner.block_ws
    ((cu_seqlens, max_len),) = block.cu_seqlens_calls
    assert cu_seqlens.tolist() == [0, 4, 6] and max_len == 4

    assert torch.equal(run([0, 2, 6]), torch.full((6, 1, 2), 7.0))
    assert len(block.cu_seqlens_calls) == 1


def test_vit_graph_runs_the_deepstack_mergers_installed_after_the_runner():
    """Qwen3-Omni replaces the deepstack mergers after its base class has built
    the runner: the replacements must run, not the never-loaded initial ones."""
    vit = SimpleNamespace(
        blocks=[_RecordingBlock()],
        merger=lambda y: y * 2,
        deepstack_visual_indexes=[0],
        deepstack_merger_list=[lambda y: y * 3],
        device=torch.device("cpu"),
        dtype=torch.float32,
        use_data_parallel=True,
    )
    with envs.SGLANG_VIT_CUDA_GRAPH_CACHE_CAPACITY.override(0):
        runner = ViTCudaGraphRunner(vit)
    vit.deepstack_merger_list = [lambda y: y * 5]

    output = runner.run(
        x=torch.zeros(6, 2),
        cu_seqlens=torch.tensor([0, 6], dtype=torch.int32),
        cu_window_seqlens=None,
        position_embeddings=None,
        rotary_pos_emb_cos=torch.ones(6, 2),
        rotary_pos_emb_sin=torch.zeros(6, 2),
    )

    # the merger output, then the deepstack output of block 0
    assert torch.equal(output, torch.tensor([2.0, 5.0]).view(1, 2, 1).expand(6, 2, 2))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
