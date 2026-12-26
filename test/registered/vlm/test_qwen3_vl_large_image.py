"""CUDA checks for the large-image Qwen3-VL vision paths."""

import sys

import pytest
import torch

from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from sglang.srt.models.qwen3_vl import Qwen3_VisionBlock, _fused_position_embedding
from sglang.srt.runtime_context import restore_context, snapshot_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils import is_sm100_supported
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.parallel_groups import publish

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-large")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="CUDA required",
)


@pytest.mark.parametrize(
    "grids,dim",
    [
        ([(1, 136, 240)], 1152),
        ([(2, 64, 128), (1, 30, 46)], 1024),
    ],
)
@torch.inference_mode()
def test_interpolate(grids, dim):
    n = sum(h * w for _, h, w in grids)
    rng = torch.Generator(device="cuda").manual_seed(93)
    embedding = VocabParallelEmbedding(
        2304, dim, enable_tp=False, params_dtype=torch.bfloat16
    ).cuda()
    table = embedding.weight.normal_(generator=rng)
    indices = torch.randint(2304, (4, n), device="cuda", generator=rng)
    weights = torch.rand((4, n, 1), device="cuda", generator=rng).bfloat16()

    combined = (table[indices] * weights).sum(0)
    expected = []
    for frame, (t, h, w) in zip(combined.split([h * w for _, h, w in grids]), grids):
        merged = frame.view(h // 2, 2, w // 2, 2, dim).transpose(1, 2)
        expected.append(merged.reshape(-1, dim).repeat(t, 1))
    actual = _fused_position_embedding(embedding, indices, weights, grids, 2)
    assert torch.equal(actual.view(torch.int16), torch.cat(expected).view(torch.int16))

    embedding.tp_size = 2
    assert _fused_position_embedding(embedding, indices, weights, grids, 2) is None


@torch.inference_mode()
def test_chunked_mlp():
    if not is_sm100_supported():
        pytest.skip("Chunked BF16 MLP requires SM10x")
    context = snapshot_context()
    try:
        publish(ServerArgs(model_path="dummy"), role="test")
        with torch.device("cuda"):
            block = Qwen3_VisionBlock(
                1152,
                16,
                4304,
                head_size=72,
                hidden_act="gelu_pytorch_tanh",
                use_data_parallel=True,
            ).bfloat16()
        assert block.mlp.can_chunk
        rng = torch.Generator(device="cuda").manual_seed(42)
        for param in block.mlp.parameters():
            param.normal_(std=0.02, generator=rng)
        for n in (32640, 36868, 65536):
            x = torch.randn(
                (n, 1, 1152), device="cuda", dtype=torch.bfloat16, generator=rng
            )
            expected = x + block.mlp(block.norm2(x))
            actual = block._apply_mlp(x)
            assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    finally:
        restore_context(context)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
