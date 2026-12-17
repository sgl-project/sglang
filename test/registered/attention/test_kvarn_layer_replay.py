# SPDX-License-Identifier: Apache-2.0
"""Exercise layer-local eager execution and CUDA graph replay with changing metadata."""

import unittest
from types import SimpleNamespace as NS

import torch

from sglang.srt.layers.attention.kvarn_backend import KVarNAttnBackend
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.mem_cache.kvarn_pool import KVarNLayout, KVarNPool
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=120, stage="base-b", runner_config="1-gpu-small")


def verify(bs, d, bits, dtype, g):
    layers = 5
    req = torch.arange(1, bs + 1, dtype=torch.int32, device="cuda")
    table = torch.zeros(bs + 1, (3 * g), dtype=torch.int32, device="cuda")
    table[1:] = (
        (torch.randperm(3 * bs, device="cuda") + 1)[:, None] * g
        + torch.arange(g, device="cuda")
    ).view(bs, -1)

    def build():
        layout = KVarNLayout(layers, 2, 4, d, bs, (3 * g) * bs, bits, group=g)
        pool = KVarNPool(
            bs * (3 * g),
            g,
            dtype,
            layers,
            "cuda",
            layout=layout,
            head_num=2,
            head_dim=d,
        )
        for t in (*pool.keys, *pool.values):
            t.zero_()
        return KVarNAttnBackend(
            NS(token_to_kv_pool=pool, req_to_token_pool=NS(req_to_token=table))
        )

    c, a = build(), build()

    def data(n):
        return [
            torch.randn(layers, n, h, d, device="cuda", dtype=dtype) for h in (4, 2, 2)
        ]

    fb = NS(
        req_pool_indices=req,
        seq_lens=torch.full_like(req, 127),
        out_cache_loc=table[1:, :127].flatten().long(),
        extend_seq_lens=torch.full_like(req, 127),
        extend_start_loc=(req - 1) * 127,
    )

    def forward(model, x, decode):
        # Visit layers in reverse on the replay path. A layer must never
        # depend on a later layer to publish its own page or tail.
        outputs = [None] * layers
        order = range(layers) if model is c else reversed(range(layers))
        for i in order:
            layer = NS(
                layer_id=i,
                attn_type=AttentionType.DECODER,
                scaling=d**-0.5,
                is_cross_attention=False,
                sliding_window_size=-1,
                logit_cap=0,
            )
            fn = model.forward_decode if decode else model.forward_extend
            outputs[i] = fn(*(t[i] for t in x), layer, fb).clone()
        return torch.stack(outputs)

    def compare(left, right):
        assert left.dtype == right.dtype == dtype
        assert torch.equal(left, right) and torch.isfinite(left).all()
        assert torch.equal(c.pool.sink_directory, a.pool.sink_directory)
        for t, u in zip(c.pool.keys + c.pool.values, a.pool.keys + a.pool.values):
            assert torch.equal(t.view(torch.uint8), u.view(torch.uint8))

    x = data(bs * 127)
    compare(forward(c, x, False), forward(a, x, False))
    fb.out_cache_loc = table[1:, 127].long().contiguous()
    fb.seq_lens.fill_(128)
    x = data(bs)
    compare(forward(c, x, True), forward(a, x, True))
    graph = torch.cuda.CUDAGraph()
    addr = [t.data_ptr() for t in a.workspace]
    with torch.cuda.graph(graph):
        result = forward(a, x, True)
    for n in (128, 129, 130):
        if n == 129 and bs > 1:
            table[2:, :128] = table[1, :128].clone()
        fb.seq_lens.fill_(n)
        fb.out_cache_loc.copy_(table[1:, n - 1])
        for t in x:
            t.normal_()
        graph.replay()
        compare(forward(c, x, True), result)
    assert addr == [t.data_ptr() for t in a.workspace]


class TestKVarNLayerReplay(CustomTestCase):
    def test_layer_order_and_prefix_reuse(self):
        torch.manual_seed(137)
        for bs, dim, bits, dtype in [
            (1, 64, 4, torch.float16),
            (4, 128, 4, torch.float16),
            (2, 128, 2, torch.bfloat16),
            (1, 256, 4, torch.float16),
        ]:
            for group in (64, 128):
                with self.subTest(bs=bs, dim=dim, bits=bits, dtype=dtype, group=group):
                    verify(bs, dim, bits, dtype, group)


if __name__ == "__main__":
    unittest.main(verbosity=2)
