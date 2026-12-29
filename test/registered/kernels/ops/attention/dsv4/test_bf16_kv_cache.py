"""A BF16 DeepSeek-V4 pool holds token slot ``loc`` as plain BF16 row ``loc``: the
stores, row gathers, C4 indexer and decode attention must all address it that way
and match FP32 references."""

import unittest

import torch

from sglang.kernels.ops.attention.dsv4.bf16_indexer import bf16_indexer_logits
from sglang.kernels.ops.attention.dsv4.compress import compress_norm_rope_store
from sglang.kernels.ops.attention.dsv4.norm_rope import (
    fused_k_norm_rope_flashmla,
    fused_q_indexer_rope_hadamard_quant,
)
from sglang.kernels.ops.kvcache.dsv4_bf16_kv_gather import (
    HEAD_DIM,
    gather_bf16_decode_workspace,
    gather_bf16_kv_rows,
)
from sglang.srt.layers.attention.dsv4.bf16_decode import (
    BF16DecodeWorkspace,
    bf16_decode_index_width,
    bf16_sparse_decode,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.deepseek_v4.common import make_legacy_context
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=58, stage="base-b-kernel-unit", runner_config="1-gpu-large")

_PAGE_SIZE = 64
_NUM_PAGES = 6
_INDEX_HEAD_DIM = 128
_ROPE_DIM = 64
# One round-to-nearest BF16 store is within 2**-8 relative; atol covers the FP32
# operation order.
_ONE_BF16_ROUNDING = dict(rtol=2**-8, atol=1e-4)


def _random_bf16(gen: torch.Generator, *shape: int) -> torch.Tensor:
    return torch.randn(shape, generator=gen, device="cuda").to(torch.bfloat16)


def _random_int32(gen: torch.Generator, low: int, high: int, *shape) -> torch.Tensor:
    return torch.randint(
        low, high, shape, generator=gen, device="cuda", dtype=torch.int32
    )


def _rope_freqs(gen: torch.Generator) -> torch.Tensor:
    angles = torch.rand(8192, _ROPE_DIM // 2, generator=gen, device="cuda") * 6.28
    return torch.polar(torch.ones_like(angles), angles)


def _rope_tail(x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    # FP32 rotation of the trailing _ROPE_DIM dims of x [T, ..., D], taken as
    # adjacent (real, imag) pairs, by freqs [T, _ROPE_DIM // 2].
    head, tail = x[..., :-_ROPE_DIM], x[..., -_ROPE_DIM:]
    pairs = torch.view_as_complex(tail.unflatten(-1, (-1, 2)).contiguous())
    freqs = freqs.view(x.shape[0], *([1] * (x.ndim - 2)), _ROPE_DIM // 2)
    return torch.cat([head, torch.view_as_real(pairs * freqs).flatten(-2)], dim=-1)


def _hadamard_rotate(x: torch.Tensor) -> torch.Tensor:
    h = torch.ones(1, 1, device="cuda")
    while h.shape[0] < x.shape[-1]:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return x @ h * x.shape[-1] ** -0.5


def _sparse_rows(gen, *, num_queries: int, swa_width: int, extra_width: int):
    """The decode gather's sources, and the rows [Q, E, D] and validity [Q, E] of
    their index entries: the SWA ones, then the compressed ones."""
    sources, rows, valid = {}, [], []
    for name, width in (("swa", swa_width), ("extra", extra_width)):
        cache = indices = lengths = None
        if width > 0:
            cache = _random_bf16(gen, _NUM_PAGES, _PAGE_SIZE * HEAD_DIM)
            pool = cache.view(-1, HEAD_DIM)
            # A quarter of the ids are out of range, on both sides.
            low, high = -_PAGE_SIZE, pool.shape[0] + _PAGE_SIZE
            indices = _random_int32(gen, low, high, num_queries, width)
            lengths = _random_int32(gen, 0, width + 1, num_queries)
            # An empty query, and an over-width length that the kernel clamps.
            lengths[0], lengths[-1] = 0, width + 2
            in_length = torch.arange(width, device="cuda") < lengths[:, None]
            valid.append(in_length & (indices >= 0) & (indices < pool.shape[0]))
            rows.append(pool[indices.long().clamp(0, pool.shape[0] - 1)])
        sources[f"{name}_cache"] = cache
        sources[f"{name}_indices"] = indices
        sources[f"{name}_lengths"] = lengths
    return sources, torch.cat(rows, dim=1), torch.cat(valid, dim=1)


@unittest.skipUnless(
    torch.cuda.is_available() and torch.version.hip is None, "requires NVIDIA CUDA"
)
class TestBF16KVCache(CustomTestCase):
    def test_stores_write_whole_rows_at_their_slot(self):
        """Slot ``loc`` is row ``loc`` at each pool's page size, where the FP8 layouts
        hold scales and page padding; a token without a target stores nothing."""
        num_tokens, eps = 40, 1e-6
        written = torch.arange(num_tokens, device="cuda") != 7
        # The main-KV K store, then the c4 index-K, c4 and c128 compressed stores.
        for head_dim, ratio, page_size in (
            (HEAD_DIM, None, 256),
            (_INDEX_HEAD_DIM, 4, 64),
            (HEAD_DIM, 4, 64),
            (HEAD_DIM, 128, 2),
        ):
            gen = torch.Generator(device="cuda").manual_seed(head_dim + page_size)
            kv = _random_bf16(gen, num_tokens, head_dim) * 3
            weight = _random_bf16(gen, head_dim) * 0.3 + 1
            freqs = _rope_freqs(gen)
            num_pages = 2 * num_tokens // page_size + 2
            num_slots = num_pages * page_size
            locs = torch.randperm(num_slots, generator=gen, device="cuda")[:num_tokens]
            cache = torch.zeros(
                (num_pages, page_size * head_dim), dtype=torch.bfloat16, device="cuda"
            )
            if ratio is None:
                positions = torch.arange(num_tokens, device="cuda") * 7
                out_loc = locs.to(torch.int32).masked_fill(~written, -1)
                args = (kv, weight, eps, freqs, positions, out_loc, cache, page_size)
                fused_k_norm_rope_flashmla(*args, bf16_store=True)
            else:
                seq_lens = torch.arange(1, num_tokens + 1, device="cuda") * ratio
                # Off its compress boundary: the decode plan stores no row.
                seq_lens[7] += 1
                positions = seq_lens - ratio
                context = make_legacy_context(num_tokens, ratio, head_dim=head_dim)
                compress_norm_rope_store(
                    kv,
                    context.make_decode_plan(seq_lens),
                    norm_weight=weight,
                    norm_eps=eps,
                    freq_cis=freqs,
                    out_loc=locs,
                    kvcache=cache.view(torch.uint8),
                    page_size=page_size,
                    bf16_store=True,
                )
            norm = torch.rsqrt(kv.float().square().mean(-1, keepdim=True) + eps)
            expected = _rope_tail(kv.float() * norm * weight.float(), freqs[positions])
            if head_dim == _INDEX_HEAD_DIM:
                # The index-K rows are stored Hadamard-rotated, like the indexer Q.
                expected = _hadamard_rotate(expected)
            rows = cache.view(-1, head_dim)
            untouched = torch.ones(num_slots, dtype=torch.bool, device="cuda")
            untouched[locs[written]] = False
            with self.subTest(head_dim=head_dim, ratio=ratio):
                torch.testing.assert_close(
                    rows[locs[written]].float(), expected[written], **_ONE_BF16_ROUNDING
                )
                self.assertEqual(int(rows[untouched].count_nonzero()), 0)

    def test_indexer_q_and_logits_match_fp32_reference(self):
        """The BF16 indexer Q rounds once and its weights carry no FP8 activation
        scale; the logits read q and K as values, through the page table."""
        num_heads, num_logical_pages, weight_scale = 64, 5, 0.137
        max_keys = num_logical_pages * _PAGE_SIZE
        key_ids = torch.arange(max_keys, device="cuda")
        # 7 rows launch one CTA per tile; 600 rows launch one CTA per row.
        for num_rows, skip_seq_len_le in ((7, None), (600, 64)):
            gen = torch.Generator(device="cuda").manual_seed(num_rows)
            q_in = _random_bf16(gen, num_rows, num_heads, _INDEX_HEAD_DIM)
            weight = _random_bf16(gen, num_rows, num_heads)
            freqs = _rope_freqs(gen)
            positions = torch.arange(num_rows, device="cuda") * 13
            q, weights = fused_q_indexer_rope_hadamard_quant(
                q_in, weight, weight_scale, freqs, positions, bf16_output=True
            )
            weights = weights.squeeze(-1)
            q_ref = _hadamard_rotate(_rope_tail(q_in.float(), freqs[positions]))
            torch.testing.assert_close(q.float(), q_ref, **_ONE_BF16_ROUNDING)
            torch.testing.assert_close(
                weights, weight.float() * weight_scale, rtol=1e-5, atol=1e-6
            )

            k_cache = _random_bf16(gen, _NUM_PAGES, _PAGE_SIZE * _INDEX_HEAD_DIM)
            seq_lens = _random_int32(gen, 0, max_keys + 1, num_rows)
            # Tile and page boundaries, and a length past the page table.
            boundary = [0, 1, 63, 64, 65, max_keys, max_keys + 9]
            seq_lens[:7] = torch.tensor(boundary, device="cuda")
            page_table = _random_int32(gen, 0, _NUM_PAGES, num_rows, num_logical_pages)
            # An unmapped page inside the sequence scores 0.
            page_table[6, 1] = -1
            # [T, P * page_rows, D]: the keys of each row in logical order.
            keys = k_cache.view(_NUM_PAGES, _PAGE_SIZE, _INDEX_HEAD_DIM).float()
            keys = keys[page_table.long().clamp_min(0)]
            keys = torch.where(page_table[:, :, None, None] >= 0, keys, 0).flatten(1, 2)
            dots = torch.einsum("thd,tjd->thj", q.float(), keys)
            expected = (dots.relu() * weights[:, :, None]).sum(1)
            logits = bf16_indexer_logits(
                q=q,
                k_cache=k_cache,
                weights=weights,
                seq_lens=seq_lens,
                page_table=page_table,
                page_rows=_PAGE_SIZE,
                skip_seq_len_le=skip_seq_len_le,
            )
            lengths = seq_lens[:, None]
            scored = lengths > (skip_seq_len_le or 0)
            defined = scored & (key_ids < lengths)
            # The rest of the last 64-key tile is written as 0.
            tail = scored & ~defined & (key_ids < (lengths + 63) // 64 * 64)
            with self.subTest(num_rows=num_rows, skip_seq_len_le=skip_seq_len_le):
                torch.testing.assert_close(
                    logits[defined], expected[defined], rtol=1e-3, atol=1e-2
                )
                self.assertTrue(torch.all(logits[tail] == 0))

    def test_row_gather_zeroes_invalid_ids(self):
        gen = torch.Generator(device="cuda").manual_seed(0)
        cache = _random_bf16(gen, _NUM_PAGES, _PAGE_SIZE * HEAD_DIM)
        rows = cache.view(-1, HEAD_DIM)
        # 37 ids: the last launch program is partly out of range.
        ids = _random_int32(gen, 0, rows.shape[0], 37)
        ids[::5], ids[1::5] = -1, rows.shape[0]
        valid = (ids >= 0) & (ids < rows.shape[0])
        expected = rows[ids.long().clamp(0, rows.shape[0] - 1)]
        out = _random_bf16(gen, 37, 1, HEAD_DIM)
        gather_bf16_kv_rows(cache=cache, ids=ids, out=out)
        self.assertTrue(torch.equal(out[:, 0], expected * valid[:, None]))

    def test_decode_gather_packs_valid_rows_in_order_across_splits(self):
        for sizes in (
            # One 16-entry chunk per split, two, then a large batch's single split.
            dict(num_queries=3, swa_width=40, extra_width=2048),
            dict(num_queries=40, swa_width=128, extra_width=200),
            dict(num_queries=512, swa_width=128, extra_width=200),
            # A layer without a compressed source.
            dict(num_queries=3, swa_width=128, extra_width=0),
        ):
            gen = torch.Generator(device="cuda").manual_seed(0)
            sources, rows, valid = _sparse_rows(gen, **sizes)
            shape = num_queries, out_width = rows.shape[0], rows.shape[1] + 5
            workspace = _random_bf16(gen, num_queries * out_width, 1, HEAD_DIM)
            out_indices = torch.empty(shape, dtype=torch.int32, device="cuda")
            out_lengths = torch.empty(num_queries, dtype=torch.int32, device="cuda")
            gather_bf16_decode_workspace(
                **sources,
                workspace=workspace,
                out_indices=out_indices,
                out_lengths=out_lengths,
            )
            packed = workspace.view(*shape, HEAD_DIM)
            counts = valid.sum(dim=1)
            columns = torch.arange(out_width, device="cuda")
            row_ids = torch.arange(num_queries * out_width, device="cuda").view(shape)
            # A query without valid rows attends one zero row.
            lengths = counts.clamp_min(1)
            expected_ids = torch.where(columns < lengths[:, None], row_ids, -1)
            with self.subTest(**sizes):
                # Boolean masks select in query, then entry order.
                in_count = columns < counts[:, None]
                self.assertTrue(torch.equal(packed[in_count], rows[valid]))
                self.assertEqual(int(packed[counts == 0, 0].count_nonzero()), 0)
                self.assertTrue(torch.equal(out_lengths.long(), lengths))
                self.assertTrue(torch.equal(out_indices.long(), expected_ids))

    def test_decode_attention_matches_fp32_reference_eager_and_replayed(self):
        """One softmax spans the SWA rows, the compressed rows and the sink when the
        batch only fits the workspace in chunks, and a captured graph follows the
        cache, index, length, query and sink values of its replay."""
        num_queries, num_heads, softmax_scale = 9, 64, HEAD_DIM**-0.5
        widths = dict(swa_width=128, extra_width=512)
        # Holds 4 of the 9 queries, so each batch takes three gather and attend calls.
        workspace = BF16DecodeWorkspace(
            device=torch.device("cuda"),
            max_num_queries=4,
            max_index_width=bf16_decode_index_width(**widths),
            num_req_slots=num_queries,
        )
        fixed = dict(
            workspace=workspace, softmax_scale=softmax_scale, head_dim_v=HEAD_DIM
        )

        def draw(seed):
            gen = torch.Generator(device="cuda").manual_seed(seed)
            sources, rows, valid = _sparse_rows(gen, num_queries=num_queries, **widths)
            q = _random_bf16(gen, num_queries, num_heads, HEAD_DIM)
            # Around the log-sum-exp of the row scores, so every head weighs its sink.
            attn_sink = 2 + 5 * torch.rand(num_heads, generator=gen, device="cuda")
            scores = torch.einsum("thd,ted->the", q.float(), rows.float())
            scores = (scores * softmax_scale).masked_fill(~valid[:, None], -torch.inf)
            sink = attn_sink[None, :, None].expand(num_queries, -1, -1)
            # The sink takes softmax weight but adds no value.
            probs = torch.cat([scores, sink], dim=-1).softmax(dim=-1)[..., :-1]
            expected = torch.einsum("the,ted->thd", probs, rows.float())
            return dict(sources, q=q, attn_sink=attn_sink), expected

        def check(out, expected):
            # The BF16 softmax weights and output each round within 2**-8 relative.
            error = (out.float() - expected).flatten(1).norm(dim=1)
            bound = 1e-2 * expected.flatten(1).norm(dim=1)
            self.assertTrue(torch.all(error <= bound), f"{error=} {bound=}")

        inputs, expected = draw(seed=0)
        check(bf16_sparse_decode(**inputs, **fixed), expected)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = bf16_sparse_decode(**inputs, **fixed)
        replay_inputs, replay_expected = draw(seed=1)
        for name, tensor in inputs.items():
            tensor.copy_(replay_inputs[name])
        graph.replay()
        check(captured, replay_expected)


if __name__ == "__main__":
    unittest.main()
