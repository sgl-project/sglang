"""Byte equivalence through repeated HIP graph replays on gfx950."""

import pytest
import torch

from sglang.kernels.ops.attention.dsa.dsa_fused_front_mxfp4 import (
    Mxfp4DsMlaRows,
    dsa_fused_front_mxfp4,
)
from sglang.kernels.ops.attention.dsa.head_gate import indexer_q_quant_head_gate
from sglang.kernels.ops.attention.dsa.index_k_norm_store import index_k_norm_store
from sglang.kernels.ops.kvcache.dsa_quant_mxfp4 import set_mla_kv_buffer_mxfp4
from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=20, suite="base-b-test-1-gpu-small-amd-mi35x")
pytestmark = pytest.mark.skipif(not is_gfx95_supported(), reason="requires gfx950")


@pytest.mark.parametrize("tokens", [1, 6, 12, 24, 48])
def test_mxfp4_fused_front_graph_replay(tokens):
    torch.manual_seed(190 + tokens)
    bf16 = dict(device="cuda", dtype=torch.bfloat16)
    heads = 32
    query = torch.randn(tokens, heads, 128, **bf16)
    key, gate = torch.randn(tokens, 128 + heads, **bf16).split((128, heads), dim=-1)
    k_nope = torch.randn(tokens, 1, 512, **bf16)
    k_pe = torch.randn(tokens, 1, 576, **bf16)[..., 512:]
    loc = torch.empty(tokens * 2, device="cuda", dtype=torch.int64)[::2]
    nw = torch.randn(128, device="cuda")
    nb = torch.randn_like(nw)
    index = torch.empty(4, 64, 132, device="cuda", dtype=torch.uint8)
    kv = torch.empty(256, 1, 400, device="cuda", dtype=torch.uint8)
    ref_index, ref_kv = torch.empty_like(index), torch.empty_like(kv)
    rows = Mxfp4DsMlaRows(k_nope, k_pe, kv, loc)
    softmax, eps, fmt = 128**-0.5, 1e-5, "ue8m0"

    def mutate(step):
        for t in (query, key, gate, k_nope, k_pe, nw, nb):
            t.normal_()
        loc.copy_(torch.arange(tokens, device="cuda") + step * 64)
        # One unique index slot zero per step; only MLA treats it as padding.
        # On T=1 keep the initial and last runs padded but exercise real writes
        # in the first replay. On larger T also write nonzero slots each step.
        if tokens > 1 or step != 1:
            loc[0] = 0
            k_nope[0].fill_(float("nan"))
            k_pe[0].fill_(float("nan"))
        for tensor in (index, kv, ref_index, ref_kv):
            tensor.fill_(0xA5)

    def fused():
        return dsa_fused_front_mxfp4(
            query,
            gate,
            key,
            nw,
            nb,
            eps,
            index.view(torch.float8_e4m3fn),
            rows,
            softmax,
            fmt,
        )

    def check(result):
        ref_q, ref_w = indexer_q_quant_head_gate(query, gate, softmax, fmt)
        index_k_norm_store(
            key, nw, nb, eps, ref_index.view(torch.float8_e4m3fn), loc.contiguous()
        )
        set_mla_kv_buffer_mxfp4(ref_kv, loc, k_nope, k_pe)
        for label, actual, expected in zip(
            ("q8", "weights", "index-K", "MLA KV"),
            (*result, index, kv),
            (ref_q, ref_w, ref_index, ref_kv),
        ):
            byte_diffs = (
                (actual.view(torch.uint8) != expected.view(torch.uint8))
                .count_nonzero()
                .item()
            )
            assert byte_diffs == 0, (label, byte_diffs)
        assert (kv[0] == 0xA5).all().item()

    mutate(0)
    check(fused())
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        captured = fused()
    for step in (1, 2):
        mutate(step)
        graph.replay()
        check(captured)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
