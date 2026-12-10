import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.ops.speculative.fused_kv_materialize import (
    FusedKVMaterializeHelper,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")

N_LAYERS = 3
NUM_KV_HEADS = 2
HEAD_DIM = 64
HIDDEN = 256
MAX_POS = 8192
CAPTURE_ROWS = 16
EAGER_ROWS = 4096


def _make_helper():
    torch.manual_seed(0)
    kv_size = NUM_KV_HEADS * HEAD_DIM
    rotary_emb = SimpleNamespace(
        rotary_dim=HEAD_DIM,
        is_neox_style=True,
        cos_sin_cache=torch.randn(MAX_POS, HEAD_DIM, device="cuda"),
    )
    layers = [
        SimpleNamespace(
            self_attn=SimpleNamespace(
                num_kv_heads=NUM_KV_HEADS,
                head_dim=HEAD_DIM,
                rotary_emb=rotary_emb,
                q_size=kv_size,
                kv_size=kv_size,
                qkv_proj=SimpleNamespace(
                    weight=torch.randn(
                        3 * kv_size, HIDDEN, dtype=torch.bfloat16, device="cuda"
                    )
                    * 0.05
                ),
                k_norm=SimpleNamespace(
                    weight=torch.rand(HEAD_DIM, dtype=torch.bfloat16, device="cuda")
                    + 0.5,
                    variance_epsilon=1e-6,
                ),
            )
        )
        for _ in range(N_LAYERS)
    ]
    return FusedKVMaterializeHelper(
        layers=layers,
        rotary_emb=rotary_emb,
        num_kv_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        device=torch.device("cuda"),
        max_position_hint=MAX_POS,
    )


def _materialize(helper, hidden, positions, out_k, out_v):
    def write(layer_idx, cache_k, cache_v):
        out_k[layer_idx].copy_(cache_k)
        out_v[layer_idx].copy_(cache_v)

    helper.materialize(ctx_hidden=hidden, positions=positions, write_layer_kv=write)


def _outputs(rows):
    shape = (N_LAYERS, rows, NUM_KV_HEADS, HEAD_DIM)
    return (
        torch.zeros(shape, dtype=torch.bfloat16, device="cuda"),
        torch.zeros(shape, dtype=torch.bfloat16, device="cuda"),
    )


def test_captured_materialize_survives_workspace_growth():
    helper = _make_helper()
    hidden = torch.randn(CAPTURE_ROWS, HIDDEN, dtype=torch.bfloat16, device="cuda")
    positions = torch.arange(CAPTURE_ROWS, dtype=torch.int64, device="cuda")
    graph_k, graph_v = _outputs(CAPTURE_ROWS)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        _materialize(helper, hidden, positions, graph_k, graph_v)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        _materialize(helper, hidden, positions, graph_k, graph_v)

    big_hidden = torch.randn(EAGER_ROWS, HIDDEN, dtype=torch.bfloat16, device="cuda")
    big_positions = torch.arange(EAGER_ROWS, dtype=torch.int64, device="cuda")
    _materialize(helper, big_hidden, big_positions, *_outputs(EAGER_ROWS))
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    filler = torch.full((EAGER_ROWS, HIDDEN), 7.0, device="cuda")

    hidden.copy_(torch.randn_like(hidden))
    positions.copy_(torch.arange(100, 100 + CAPTURE_ROWS, device="cuda"))
    graph.replay()
    expected_k, expected_v = _outputs(CAPTURE_ROWS)
    _materialize(_make_helper(), hidden, positions, expected_k, expected_v)
    torch.cuda.synchronize()

    assert torch.equal(graph_k, expected_k)
    assert torch.equal(graph_v, expected_v)
    assert torch.all(filler == 7.0)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
