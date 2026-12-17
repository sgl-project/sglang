# SPDX-License-Identifier: Apache-2.0
import unittest
from dataclasses import replace
from types import SimpleNamespace

import torch

from sglang.srt.layers.attention.kvarn_backend import KVarNAttnBackend
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.mem_cache.allocator import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.kvarn_pool import KVarNLayout, KVarNPool, adaptive_kv_splits
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b", runner_config="1-gpu-small")


def unpack(buffers, key, bits, page):
    p, m, sink, _ = (t[0] for t in buffers)
    g, d = p.shape[2], sink.shape[-1]
    a, b, c = m[page].float().split([d, d, g] if key else [g, g, d], 1)
    codes = torch.stack(
        [(p[page] >> i) & (2**bits - 1) for i in range(0, 8, bits)], -1
    ).flatten(2)
    if key:
        decoded = codes * a[:, None] + b[:, None]
        decoded *= c[:, :, None]
    else:
        decoded = codes * a[:, :, None] + b[:, :, None]
        decoded *= c[:, None]
    return decoded.to(sink.dtype).transpose(0, 1)


class TestKVarN(CustomTestCase):
    def test_budget(self):
        for bits in [4, 2]:
            layout = KVarNLayout(3, 2, 8, 128, 4, 256, bits)
            budget = layout.fixed_bytes + layout.page_bytes * 9 - 1
            self.assertEqual(layout.capacity(budget), 512)
            self.assertEqual(layout.capacity(layout.fixed_bytes - 1), 0)
            pool = KVarNPool(
                512,
                64,
                torch.float16,
                3,
                "cuda",
                layout=layout,
                head_num=2,
                head_dim=128,
            )
            self.assertLessEqual(
                sum(pool.get_kv_size_bytes()) + layout.workspace_bytes, budget
            )
            for row in pool.sink_directory:
                self.assertEqual(row.data_ptr() % 16, 0)
            self.assertLessEqual(pool.allocated_bytes + layout.workspace_bytes, budget)
        for d, g, b in [(96, 64, 4), (128, 32, 4), (128, 64, 3)]:
            with self.assertRaises(ValueError):
                KVarNLayout(1, 2, 8, d, 4, 256, b, g)

    def test_sink_reclamation(self):
        from sglang.kernels.ops.attention.kvarn.quant import _bind_sinks

        # Keep one reader pinned while another cycles through more physical
        # pages than fit in the sink bank. Page 2 must fall back to packed KV.
        directory = torch.zeros(9, device="cuda", dtype=torch.int32)
        table = torch.zeros((3, 64), device="cuda", dtype=torch.int32)
        req = torch.tensor([1, 2], device="cuda", dtype=torch.int64)
        seq = torch.full_like(req, 64)
        loc = torch.tensor([127, 191], device="cuda", dtype=torch.int64)

        def bind():
            _bind_sinks[(1,)](
                directory, table, req, seq, None, None, loc, 64, 2, 64, 6, 8, True
            )

        table[1:, 0] = loc - 63
        bind()
        self.assertEqual(directory[6 + 1].item(), 1)
        seq[0] = 65
        for page in range(3, 14):
            table[2, 0] = page * 64
            loc[1] = page * 64 + 63
            bind()
            self.assertEqual(directory[0].item(), 1)
            self.assertEqual(directory[directory[8] - 1].item(), page)
        self.assertFalse((directory[:6] == 2).any())
        seq[1] = 65
        table[2, 0] = 128
        bind()
        self.assertEqual(directory[8].item(), 0)
        table[2, 0] = 64
        bind()
        self.assertEqual(directory[8].item(), 1)

    def test_tp_shards(self):
        # Simulate independent ranks, including KV replication when TP > H.
        torch.manual_seed(132)
        d, g = 64, 64
        table = torch.arange(g, 4 * g, device="cuda", dtype=torch.int32).view(1, -1)
        req = torch.zeros(1, device="cuda", dtype=torch.int64)
        length = torch.full_like(req, 2 * g + 1)
        layer = SimpleNamespace(
            layer_id=0,
            attn_type=AttentionType.DECODER,
            scaling=d**-0.5,
            is_cross_attention=False,
            sliding_window_size=-1,
            logit_cap=0,
        )
        inputs = [
            torch.randn(2 * g + 2, h, d, device="cuda", dtype=torch.bfloat16)
            for h in (8, 2, 2)
        ]

        def run(tp, rank):
            kv = max(1, 2 // tp)
            cfg = KVarNLayout(1, kv, 8 // tp, d, 1, 2 * g + 1, 2)
            pool = KVarNPool(
                3 * g, g, torch.bfloat16, 1, "cuda", layout=cfg, head_num=kv, head_dim=d
            )
            attn = KVarNAttnBackend(
                SimpleNamespace(
                    token_to_kv_pool=pool,
                    req_to_token_pool=SimpleNamespace(req_to_token=table),
                )
            )
            self.assertEqual(pool.keys[2].dtype, torch.float16)
            fb = SimpleNamespace(
                req_pool_indices=req,
                seq_lens=length,
                out_cache_loc=table[0, : 2 * g + 1].long(),
                extend_start_loc=req.int(),
                extend_seq_lens=length.int(),
            )
            q, k, v = inputs
            start = rank * 2 // tp
            x = [
                q.chunk(tp, dim=1)[rank],
                k[:, start : start + kv],
                v[:, start : start + kv],
            ]
            prefill = attn.forward_extend(*(t[:-1] for t in x), layer, fb).clone()
            fb.seq_lens = length + 1
            fb.out_cache_loc = table[0, 2 * g + 1 :].long()[:1]
            decode = attn.forward_decode(*(t[-1:] for t in x), layer, fb).clone()
            return torch.cat([prefill, decode])

        ref = run(1, 0)
        for tp in (2, 4):
            output = torch.cat([run(tp, i) for i in range(tp)], dim=1)
            torch.testing.assert_close(output, ref, rtol=0.01, atol=0.003)

    def test_dispatch(self):
        for pages, expected in (
            (15, 1),
            (16, 16),
            (80, 16),
            (81, 32),
            (256, 32),
            (257, 64),
        ):
            self.assertEqual(adaptive_kv_splits(pages * 64, 64), expected)
        self.assertEqual(adaptive_kv_splits(80 * 64 + 1, 64), 32)
        cfg = KVarNLayout(1, 2, 12, 128, 32, 128, 4, splits=32, adaptive=True)
        self.assertEqual(cfg.decode_splits(29, 58), 32)
        self.assertEqual(cfg.decode_splits(30, 58), 1)
        self.assertEqual(replace(cfg, adaptive=False).decode_splits(30, 58), 32)
        self.assertEqual(
            cfg.workspace_bytes - replace(cfg, splits=8).workspace_bytes,
            4 * 32 * 12 * (32 - 8) * 130,
        )
        with self.assertRaises(ValueError):
            replace(cfg, splits=12)

    def test_split_replay(self):
        # The same graph must accept empty splits, a full history, and a
        # partial last page without ever reading stale reduction slots.
        torch.manual_seed(137)
        d = 128
        cfg = KVarNLayout(1, 2, 4, d, 2, 128, 4, splits=64)
        pool = KVarNPool(
            8192, 64, torch.float16, 1, "cuda", layout=cfg, head_num=2, head_dim=d
        )
        table = torch.arange(64, 8256, device="cuda", dtype=torch.int32).view(1, -1)
        for t in (*pool.keys, *pool.values):
            if t.dtype == torch.uint8:
                t.random_(0, 256)
            else:
                t.uniform_(-0.25, 0.25)
        initial = [t.clone() for t in (*pool.keys, *pool.values)]
        backend = KVarNAttnBackend(
            SimpleNamespace(
                token_to_kv_pool=pool,
                req_to_token_pool=SimpleNamespace(req_to_token=table),
            )
        )
        for a, b in zip(initial, (*pool.keys, *pool.values)):
            self.assertTrue(torch.equal(a, b))
        layer = SimpleNamespace(
            layer_id=0,
            attn_type=AttentionType.DECODER,
            scaling=d**-0.5,
            is_cross_attention=False,
            sliding_window_size=-1,
            logit_cap=0,
        )
        fb = SimpleNamespace(
            req_pool_indices=torch.zeros(1, device="cuda", dtype=torch.int32),
            seq_lens=torch.ones(1, device="cuda", dtype=torch.int32),
            out_cache_loc=torch.zeros(1, device="cuda", dtype=torch.int64),
        )
        x = [
            torch.randn(1, h, d, device="cuda", dtype=torch.float16) for h in (4, 2, 2)
        ]
        refs = {}
        for splits in (8, 1, 16, 32, 64):
            backend.plans[64] = (splits, 4)
            backend.forward_decode(*x, layer, fb)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = backend.forward_decode(*x, layer, fb)
            for n in (8192, 1, 65, 2049):
                fb.seq_lens.fill_(n)
                graph.replay()
                got = out.clone()
                self.assertTrue(got.isfinite().all())
                if splits == 8:
                    refs[n] = got
                torch.testing.assert_close(got, refs[n], atol=0.005, rtol=0.01)

    def test_cache(self):
        for bs, d, bits in [
            (1, 64, 4),
            (2, 128, 4),
            (2, 256, 4),
            (2, 128, 2),
            (1, 256, 2),
        ]:
            for g in (64, 128):
                with self.subTest(bs=bs, d=d, bits=bits, g=g):
                    self.exercise(bs, d, bits, g)

    def exercise(self, bs, d, bits, g):
        last, after, capacity = g - 1, g + 1, 2 * g
        torch.manual_seed(42)
        layout = KVarNLayout(1, 2, 4, d, bs, 256, bits, group=g)
        pool = KVarNPool(
            capacity * bs,
            g,
            torch.float16,
            1,
            "cuda",
            layout=layout,
            head_num=2,
            head_dim=d,
        )
        alloc = PagedTokenToKVPoolAllocator(
            pool.size, g, pool.dtype, "cuda", pool, False
        )
        table = torch.zeros((bs + 1, capacity + 1), device="cuda", dtype=torch.int32)
        attn = KVarNAttnBackend(
            SimpleNamespace(
                token_to_kv_pool=pool,
                req_to_token_pool=SimpleNamespace(req_to_token=table),
            )
        )
        self.assertIs(attn.req_to_token_pool.req_to_token, table)
        layer = SimpleNamespace(
            layer_id=0,
            attn_type=AttentionType.DECODER,
            scaling=d**-0.5,
            is_cross_attention=False,
            sliding_window_size=-1,
            logit_cap=0,
        )
        rows = torch.arange(1, bs + 1, dtype=torch.int32, device="cuda")

        def random(n):
            return [
                torch.randn((n, h, d), device="cuda", dtype=pool.dtype)
                for h in (4, 2, 2)
            ]

        def run(q, k, v, loc, n):
            fb = SimpleNamespace(
                req_pool_indices=rows,
                seq_lens=torch.full_like(rows, n),
                out_cache_loc=loc,
                extend_start_loc=torch.arange(bs, device="cuda", dtype=torch.int32) * n,
                extend_seq_lens=torch.full_like(rows, n),
            )
            return attn.forward_extend(q, k, v, layer, fb)

        graph = torch.cuda.CUDAGraph()
        addresses = [t.data_ptr() for t in attn.workspace]
        fb = SimpleNamespace(
            req_pool_indices=rows,
            seq_lens=torch.full_like(rows, g),
            out_cache_loc=torch.zeros(bs, dtype=torch.long, device="cuda"),
        )
        x = random(bs)
        for trial in range(3):
            loc = alloc.alloc(bs * capacity).view(bs, capacity)
            table[1:, :capacity] = loc
            q, k, v = random(last * bs)
            prefill = run(q, k, v, loc[:, :last].flatten(), last)
            for i in range(bs):
                sl = slice(i * last, (i + 1) * last)
                expected = torch.nn.functional.scaled_dot_product_attention(
                    q[sl].float().transpose(0, 1),
                    k[sl].float().transpose(0, 1).repeat_interleave(2, 0),
                    v[sl].float().transpose(0, 1).repeat_interleave(2, 0),
                    is_causal=True,
                )
                torch.testing.assert_close(
                    prefill[sl].view(last, 4, d).float(),
                    expected.transpose(0, 1),
                    rtol=0.01,
                    atol=0.005,
                )
            fb.seq_lens.fill_(g)
            fb.out_cache_loc.copy_(loc[:, last])
            for dst, src in zip(x, random(bs)):
                dst.copy_(src)
            eager = attn.forward_decode(*x, layer, fb).clone()
            if trial == 0:
                with torch.cuda.graph(graph):
                    out = attn.forward_decode(*x, layer, fb)
            graph.replay()
            torch.testing.assert_close(out, eager, rtol=0, atol=0)
            first_slot = pool.sink_directory[0, layout.sink_slots + 1].item() - 1
            self.assertGreaterEqual(first_slot, 0)
            for buf, prompt, token in [(pool.keys, k, x[1]), (pool.values, v, x[2])]:
                rotated = torch.cat([prompt[:last], token[:1]]) @ attn.rotation
                torch.testing.assert_close(
                    buf[2][0, first_slot].transpose(0, 1),
                    rotated,
                    rtol=0.01,
                    atol=0.003,
                )
            # Page is now immutable. Redirect the second reader to the first prefix.
            table[1:, :g] = loc[0, :g]
            fb.seq_lens.fill_(after)
            fb.out_cache_loc.copy_(loc[:, g])
            for dst, src in zip(x, random(bs)):
                dst.copy_(src)
            graph.replay()
            self.assertTrue(
                (
                    pool.sink_directory[0, layout.sink_slots + rows] == first_slot + 1
                ).all()
            )

            def protected(buf, slot=first_slot):
                return buf[2][0, slot].transpose(0, 1)

            def full(buf, cur, rotation=attn.rotation):
                return (
                    torch.cat([protected(buf), cur @ rotation])
                    .transpose(0, 1)
                    .repeat_interleave(2, 0)
                    .float()
                )

            h = attn.rotation
            for i in range(bs):
                keys = full(pool.keys, x[1][i : i + 1])
                vals = full(pool.values, x[2][i : i + 1])
                ref = torch.nn.functional.scaled_dot_product_attention(
                    (x[0][i] @ h).float()[:, None], keys, vals
                )
                torch.testing.assert_close(
                    out[i].view(4, d).float(),
                    ref[:, 0] @ h.float(),
                    rtol=0.01,
                    atol=0.003,
                )
            # Extend both private tails, finishing a second physical page.
            # A different request sharing the first page cannot retire its sink.
            prior_sink = pool.keys[2][0, first_slot].clone()
            q2, k2, v2 = random(last * bs)
            extend = SimpleNamespace(
                req_pool_indices=rows,
                seq_lens=torch.full_like(rows, capacity),
                out_cache_loc=loc[:, after:].flatten(),
                extend_start_loc=torch.arange(bs, device="cuda", dtype=torch.int32)
                * last,
                extend_seq_lens=torch.full_like(rows, last),
            )
            got = attn.forward_extend(q2, k2, v2, layer, extend)
            torch.testing.assert_close(
                prior_sink, pool.keys[2][0, first_slot], rtol=0, atol=0
            )
            for i in range(bs):
                second = loc[i, g] // g
                self.assertFalse(
                    (pool.sink_directory[0, : layout.sink_slots] == second).any()
                )
                sl = slice(last * i, last * (i + 1))

                mask = (
                    torch.arange(capacity, device="cuda")[None, :]
                    <= torch.arange(after, capacity, device="cuda")[:, None]
                )
                expected = torch.nn.functional.scaled_dot_product_attention(
                    (q2[sl] @ h).float().transpose(0, 1),
                    full(pool.keys, torch.cat([x[1][i : i + 1], k2[sl]])),
                    full(pool.values, torch.cat([x[2][i : i + 1], v2[sl]])),
                    attn_mask=mask,
                )
                torch.testing.assert_close(
                    got[sl].view(last, 4, d).float(),
                    expected.transpose(0, 1) @ h.float(),
                    rtol=0.01,
                    atol=0.005,
                )
            # Re-read both pages through the graph: only page zero bypasses the codec.
            fb.seq_lens.fill_(capacity + 1)
            fb.out_cache_loc.zero_()
            graph.replay()
            decoded = out.clone()
            for i in range(bs):
                second = loc[i, g] // g
                history_kv = []
                for buf, key, width, token in [
                    (pool.keys, True, 4, x[1]),
                    (pool.values, False, bits, x[2]),
                ]:
                    values = torch.cat(
                        [
                            protected(buf),
                            unpack(buf, key, width, second),
                            (token[i] @ h)[None],
                        ]
                    )
                    history_kv.append(
                        values.transpose(0, 1).repeat_interleave(2, 0).float()
                    )
                ref = torch.nn.functional.scaled_dot_product_attention(
                    (x[0][i] @ h).float()[:, None], *history_kv
                )
                torch.testing.assert_close(
                    decoded[i].view(4, d).float(),
                    ref[:, 0] @ h.float(),
                    rtol=0.01,
                    atol=0.005,
                )
            self.assertEqual(addresses, [t.data_ptr() for t in attn.workspace])
            alloc.free(loc.flatten())
            self.assertEqual(alloc.available_size(), bs * capacity)


if __name__ == "__main__":
    unittest.main(verbosity=2)
