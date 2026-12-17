# SPDX-License-Identifier: Apache-2.0
import unittest
from types import SimpleNamespace as NS

import torch

from sglang.srt.layers.attention.kvarn_backend import (
    KVarNAttnBackend,
    KVarNMultiStepDraftBackend,
)
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.mem_cache.kvarn_pool import KVarNLayout, KVarNPool
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=100, stage="base-b", runner_config="1-gpu-small")


class TestKVarNSpec(CustomTestCase):
    def test_accept_and_reject(self):
        for g, bits, d in [(64, 4, 64), (128, 2, 128)]:
            with self.subTest(g=g, bits=bits):
                self.exercise(g, bits, d)

    def exercise(self, g, bits, d):
        torch.manual_seed(31967)
        width, bs = 4, 2
        cfg = KVarNLayout(1, 2, 4, d, bs, 6 * g, bits, group=g, verify_width=width)
        req = torch.tensor([2, 1], device="cuda")
        table = torch.arange(9 * g, device="cuda", dtype=torch.int32).view(3, -1)
        layer = NS(
            layer_id=0,
            attn_type=AttentionType.DECODER,
            scaling=d**-0.5,
            is_cross_attention=False,
            sliding_window_size=-1,
            logit_cap=0,
        )

        def build():
            pool = KVarNPool(
                9 * g, g, torch.float16, 1, "cuda", layout=cfg, head_num=2, head_dim=d
            )
            for t in pool.keys + pool.values:
                t.zero_()
            return KVarNAttnBackend(
                NS(token_to_kv_pool=pool, req_to_token_pool=NS(req_to_token=table))
            )

        def state(model):
            return (*model.pool.keys, *model.pool.values, model.pool.sink_directory)

        def data(n):
            return [
                torch.randn(n, h, d, device="cuda", dtype=torch.half) for h in (4, 2, 2)
            ]

        def batch(prefix, lengths, mode):
            rows = torch.arange(int(lengths.max()), device="cuda")
            loc = table[req[:, None], prefix[:, None] + rows]
            return NS(
                req_pool_indices=req,
                seq_lens=prefix + lengths,
                extend_start_loc=(lengths.cumsum(0) - lengths).int(),
                extend_seq_lens=lengths.int(),
                out_cache_loc=loc[rows < lengths[:, None]].long(),
                forward_mode=mode,
            )

        target, draft, ref = build(), build(), build()
        steps = KVarNMultiStepDraftBackend(draft, 1, width + 1)
        prefix = torch.tensor([g - 2, 2 * g - 2], device="cuda")
        init = batch(torch.zeros_like(prefix), prefix, ForwardMode.EXTEND)
        history = data(int(prefix.sum()))
        for m in (target, draft, ref):
            m.forward_extend(*history, layer, init)
        lengths = torch.full_like(prefix, width)
        verify = batch(prefix, lengths, ForwardMode.TARGET_VERIFY)
        verify.seq_lens = prefix
        x = data(bs * width)
        before = [t.clone() for t in state(target)]
        target.forward_extend(*x, layer, verify)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = target.forward_extend(*x, layer, verify)
        for lens in ([1, 3], [4, 1]):
            for t in x:
                t.normal_()
            verify.out_cache_loc.copy_(
                batch(prefix, lengths, ForwardMode.TARGET_VERIFY).out_cache_loc
            )
            graph.replay()
            for a, b in zip(before, state(target)):
                self.assertTrue(torch.equal(a, b))
            for i, step in enumerate(steps.attn_backends):
                single = NS(
                    req_pool_indices=req,
                    seq_lens=prefix,
                    forward_mode=ForwardMode.DECODE,
                    out_cache_loc=verify.out_cache_loc[i::width],
                )
                got = step.forward_decode(*(t[i::width] for t in x), layer, single)
                torch.testing.assert_close(got, out[i::width], rtol=0.01, atol=0.005)
            accepted = torch.tensor(lens, device="cuda", dtype=torch.int32)
            mask = (torch.arange(width, device="cuda") < accepted[:, None]).flatten()
            expected = ref.forward_extend(
                *(t[mask] for t in x),
                layer,
                batch(prefix, accepted, ForwardMode.EXTEND),
            )
            torch.testing.assert_close(out[mask], expected, rtol=0.01, atol=0.005)
            target.pool.commit_verified(
                req, prefix, verify.out_cache_loc, accepted, width
            )
            extend = batch(prefix, lengths, ForwardMode.DRAFT_EXTEND_V2)
            extend.spec_info = NS(num_accept_tokens=accepted)
            draft.forward_extend(*x, layer, extend)
            for m in (target, draft):
                for a, b in zip(state(ref), state(m)):
                    self.assertTrue(torch.equal(a, b))
            prefix.add_(accepted)
            before = [t.clone() for t in state(target)]


if __name__ == "__main__":
    unittest.main(verbosity=2)
