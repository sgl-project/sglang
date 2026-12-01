import unittest
from types import SimpleNamespace

import torch

from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-large")

# gpt-oss-20b attention: 64 query heads over 8 KV heads, head dim 64, sinks,
# 128-token windows (layers pass 127) on every other layer.
HEADS, KV_HEADS, HEAD_DIM, WINDOW = 64, 8, 64, 127
ROW_SLOTS = 2048


def _make_backend(page_size):
    # Row r's token p lives in slot page_size + r * ROW_SLOTS + p: page aligned,
    # with the first page left as padding.
    pool = MHATokenToKVPool(
        size=2 * ROW_SLOTS,
        page_size=page_size,
        dtype=torch.bfloat16,
        head_num=KV_HEADS,
        head_dim=HEAD_DIM,
        layer_num=1,
        device="cuda",
        enable_memory_saver=False,
    )
    req_pool = SimpleNamespace(
        row_width=ROW_SLOTS,
        req_to_token=torch.arange(
            page_size, page_size + 2 * ROW_SLOTS, device="cuda", dtype=torch.int32
        ).view(2, ROW_SLOTS),
    )
    runner = SimpleNamespace(
        sliding_window_size=WINDOW,
        model_config=SimpleNamespace(
            is_encoder_decoder=False,
            context_len=ROW_SLOTS,
            attention_arch=AttentionArch.MHA,
            is_local_attention_model=False,
            head_dim=HEAD_DIM,
            hf_text_config=SimpleNamespace(num_attention_heads=HEADS),
            get_num_kv_heads=lambda _: KV_HEADS,
        ),
        device="cuda",
        req_to_token_pool=req_pool,
        token_to_kv_pool=pool,
        kv_cache_dtype=torch.bfloat16,
        kv_cache_dtype_str="auto",
        page_size=page_size,
        is_draft_worker=False,
        runner_ids=RunnerIds(
            req_to_token=req_pool.req_to_token,
            token_to_kv_pool_allocator=SimpleNamespace(hands_out_virtual_ids=False),
            token_to_kv_pool=pool,
            page_size=page_size,
            device="cuda",
        ),
    )
    return FlashAttentionBackend(runner)


def _extend_batch(reqs, page_size):
    """reqs: (row, seq_len, prefix_len) per request; the prefix is already cached."""
    seq_lens = [seq_len for _, seq_len, _ in reqs]
    prefix_lens = [prefix_len for _, _, prefix_len in reqs]
    extend_lens = [s - p for s, p in zip(seq_lens, prefix_lens)]
    out_cache_loc = torch.cat(
        [
            torch.arange(
                page_size + row * ROW_SLOTS + p, page_size + row * ROW_SLOTS + s
            )
            for row, s, p in reqs
        ]
    ).cuda()
    starts = torch.tensor([0] + extend_lens[:-1]).cumsum(0)
    return ForwardBatch(
        forward_mode=ForwardMode.EXTEND,
        batch_size=len(reqs),
        input_ids=torch.zeros(sum(extend_lens), device="cuda", dtype=torch.int64),
        req_pool_indices=torch.tensor([row for row, _, _ in reqs], device="cuda"),
        seq_lens=torch.tensor(seq_lens, device="cuda"),
        seq_lens_cpu=torch.tensor(seq_lens),
        seq_lens_sum=sum(seq_lens),
        out_cache_loc=out_cache_loc,
        extend_num_tokens=sum(extend_lens),
        extend_prefix_lens_cpu=prefix_lens,
        extend_seq_lens_cpu=extend_lens,
        extend_seq_lens=torch.tensor(extend_lens, device="cuda"),
        extend_prefix_lens=torch.tensor(prefix_lens, device="cuda"),
        extend_start_loc=starts.cuda(),
    )


class TestFlashAttentionDeterministicExtend(CustomTestCase):
    """BUG REGRESSION (#43055). Under deterministic inference, a token's
    attention output on the fa3 backend must not change with what else is in
    its extend batch, nor with where its extend starts (the end of a cached
    prefix or of a prefill chunk). Both broke greedy determinism for gpt-oss
    on H100: full-attention rows followed the longest extend in the batch, and
    sliding-window rows followed the split point."""

    def setUp(self):
        if torch.cuda.get_device_capability()[0] != 9:
            self.skipTest("FA3's SM90 kernels")
        torch.manual_seed(0)
        override = get_context().override_server_args(
            enable_deterministic_inference=True
        )
        override.install()
        self.addCleanup(override.restore)
        shape = (2, ROW_SLOTS)
        self.q = torch.randn(*shape, HEADS, HEAD_DIM, device="cuda").bfloat16()
        self.k = torch.randn(*shape, KV_HEADS, HEAD_DIM, device="cuda").bfloat16()
        self.v = torch.randn_like(self.k)
        self.sinks = torch.randn(HEADS, device="cuda").bfloat16()

    def _extend(self, backend, layer, reqs, graph_pad_rows=0):
        """Per-request outputs [extend_len, HEADS * HEAD_DIM] of one extend;
        graph_pad_rows appends query rows past the batch, as a CUDA graph does."""
        batch = _extend_batch(reqs, backend.page_size)
        q, k, v = (
            torch.cat([t[row, prefix:seq] for row, seq, prefix in reqs])
            for t in (self.q, self.k, self.v)
        )
        q = torch.cat([q, q.new_ones(graph_pad_rows, *q.shape[1:])])
        backend.init_forward_metadata(batch)
        out = backend.forward_extend(q, k, v, layer, batch, sinks=self.sinks)
        return list(out[: batch.extend_num_tokens].split(batch.extend_seq_lens_cpu))

    def _layer(self, window):
        return RadixAttention(
            HEADS,
            HEAD_DIM,
            HEAD_DIM**-0.5,
            num_kv_heads=KV_HEADS,
            layer_id=0,
            sliding_window_size=window,
        )

    def _assert_bitwise(self, actual, expected, what):
        diff = int((actual != expected).sum())
        self.assertEqual(diff, 0, f"{what}: {diff} of {actual.numel()} differ")

    def test_full_attention_rows_ignore_the_longest_extend_in_the_batch(self):
        backend, layer = _make_backend(page_size=1), self._layer(-1)
        self._extend(backend, layer, [(0, 700, 0), (1, 1200, 0)])  # fill the cache
        for extend_len in (1, 4, 8):
            victim = (0, 700, 700 - extend_len)
            alone = self._extend(backend, layer, [victim])[0]
            batched = self._extend(backend, layer, [victim, (1, 1200, 1100)])[0]
            self._assert_bitwise(batched, alone, f"{extend_len}-token extend")

    def test_window_rows_ignore_where_the_extend_starts(self):
        for page_size in (1, 16):
            backend, layer = _make_backend(page_size), self._layer(WINDOW)
            whole = self._extend(backend, layer, [(0, 600, 0)])[0]
            for prefix_len in (16, 112, 400):
                part = self._extend(backend, layer, [(0, 600, prefix_len)])[0]
                self._assert_bitwise(
                    part, whole[prefix_len:], f"page {page_size} prefix {prefix_len}"
                )

    def test_window_rows_match_a_float32_reference(self):
        """Aligning a window extend to the query tile grid must keep each
        query's own window and output row, with pages and graph padding."""
        seq_len, prefix_len = 600, 200
        pos = torch.arange(seq_len, device="cuda")
        mask = (pos[None] <= pos[prefix_len:, None]) & (
            pos[None] >= pos[prefix_len:, None] - WINDOW
        )
        group = HEADS // KV_HEADS
        q = self.q[0, prefix_len:seq_len].float()
        k = self.k[0, :seq_len].float().repeat_interleave(group, dim=1)
        v = self.v[0, :seq_len].float().repeat_interleave(group, dim=1)
        scores = torch.einsum("qhd,khd->hqk", q, k) * HEAD_DIM**-0.5
        scores = scores.masked_fill(~mask[None], float("-inf"))
        sink = self.sinks.float()[:, None, None].expand(-1, scores.shape[1], 1)
        probs = torch.cat([scores, sink], dim=-1).softmax(-1)[..., :-1]
        expected = torch.einsum("hqk,khd->qhd", probs, v).flatten(1)
        for page_size in (1, 16):
            backend, layer = _make_backend(page_size), self._layer(WINDOW)
            self._extend(backend, layer, [(0, seq_len, 0)])  # fill the cache
            reqs = [(0, seq_len, prefix_len)]
            out = self._extend(backend, layer, reqs, graph_pad_rows=5)[0]
            torch.testing.assert_close(
                out.float().view_as(expected), expected, atol=2e-2, rtol=0
            )


if __name__ == "__main__":
    unittest.main()
