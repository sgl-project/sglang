"""Eager MPS QSA using scheduler metadata, paged KV and a real QSA indexer."""

from types import SimpleNamespace

import pytest
import torch

from sglang.test.ci.ci_register import register_mps_ci

register_mps_ci(est_time=10, suite="extra-unit-test-mps")

pytestmark = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="requires Apple MPS"
)


@pytest.fixture
def layer():
    from sglang.srt.runtime_context import create_context, use_context
    from sglang.srt.server_args import ServerArgs

    args = ServerArgs(
        model_path="dummy", device="mps", attention_backend="torch_native"
    )
    with use_context(create_context(args, role="test")), torch.inference_mode():
        yield _Layer


class _Layer:
    def __init__(self, pages, context):
        from sglang.srt.layers.attention.qsa.qsa_indexer import QSAIndexer
        from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
            QwenSparseAttnBackend,
        )
        from sglang.srt.layers.radix_attention import RadixAttention
        from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding
        from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool

        ratio, page = 2, 8
        cfg = SimpleNamespace(
            hidden_size=32,
            indexer_n_heads=4,
            indexer_kv_heads=1,
            indexer_head_dim=16,
            indexer_budget=512 * ratio,
            indexer_compress_ratio=ratio,
        )
        self.table = torch.zeros(
            len(pages) + 1, context, dtype=torch.int32, device="mps"
        )
        for req, layout in enumerate(pages, start=1):
            slots = (
                torch.as_tensor(layout)[:, None] * page + torch.arange(page)
            ).flatten()[:context]
            self.table[req, : slots.numel()] = slots.to("mps")
        self.pool = QSATokenToKVPool(
            size=(max(max(p) for p in pages) + 1) * page,
            dtype=torch.bfloat16,
            page_size=page,
            head_num=1,
            head_dim=64,
            full_attention_layer_ids=[0],
            device="mps",
            mamba_pool=None,
            qsa_index_kv_heads=1,
            qsa_index_head_dim=16,
            qsa_token_topk=cfg.indexer_budget,
            qsa_compress_ratio=ratio,
            num_request_slots=self.table.shape[0],
        )
        runner = SimpleNamespace(
            device="mps",
            req_to_token_pool=SimpleNamespace(req_to_token=self.table),
            token_to_kv_pool=self.pool,
            model_config=SimpleNamespace(hf_text_config=cfg, context_len=context),
        )
        self.backend = QwenSparseAttnBackend(runner)
        rope = RotaryEmbedding(16, 8, context, 10000, True, torch.bfloat16)
        self.indexer = QSAIndexer(cfg, 0, rotary_emb=rope).to("mps", torch.bfloat16)
        self.attn = RadixAttention(2, 64, 0.125, 1, 0)
        gen = torch.Generator().manual_seed(12)

        def sample(*shape):
            return torch.randn(shape, generator=gen).to("mps", torch.bfloat16)

        self.indexer.index_qk_proj.weight.copy_(
            sample(*self.indexer.index_qk_proj.weight.shape) * 0.1
        )
        self.hidden = sample(context, 32)
        self.q, self.k, self.v = (sample(context, h, 64) for h in (2, 1, 1))

    def step(self, req, start, end, *, decode=False):
        from sglang.srt.model_executor.forward_batch_info import (
            ForwardBatch,
            ForwardMode,
        )

        pos = torch.arange(start, end, device="mps")
        batch = ForwardBatch(
            forward_mode=ForwardMode.DECODE if decode else ForwardMode.EXTEND,
            batch_size=1,
            input_ids=pos,
            positions=pos,
            req_pool_indices=torch.tensor([req], device="mps"),
            seq_lens=torch.tensor([end], device="mps"),
            seq_lens_cpu=torch.tensor([end]),
            seq_lens_sum=end,
            out_cache_loc=self.table[req, start:end],
            extend_seq_lens=torch.tensor([end - start], device="mps"),
            extend_seq_lens_cpu=[end - start],
        )
        self.backend.init_forward_metadata(batch)
        meta = self.backend.get_indexer_metadata(0, batch)
        selected = self.indexer(self.hidden[start:end], pos, batch, meta)
        attend = self.backend.forward_decode if decode else self.backend.forward_extend
        out = attend(
            self.q[start:end],
            self.k[start:end],
            self.v[start:end],
            self.attn,
            batch,
            topk_indices=selected,
        )
        return selected.cpu(), out.cpu()

    def index_state(self, req, length):
        ratio = self.pool.qsa_compress_ratio
        complete = self.table[req, : length // ratio * ratio : ratio].long() // ratio
        pending = torch.arange(length % ratio, device="mps") + req * ratio
        return (
            self.pool.get_qsa_compressed_k_buffer(0)[complete].cpu(),
            self.pool.get_qsa_key_state_buffer(0)[pending].cpu(),
            self.pool.qsa_rope_position_buffer[pending].cpu(),
        )


def test_prefill_chunk_and_page_aligned_prefix_hit(layer):
    # Requests 1 and 2 share only one full-KV page. Request 3 is a cold replay
    # on entirely different slots, including the same prompt and suffix.
    m = layer([(6, 1, 3), (6, 7, 5), (10, 9, 8)], 24)
    cold_ids, cold_out = m.step(3, 0, 15)
    m.step(1, 0, 8)
    for req in (1, 2):
        ids, out = m.step(req, 8, 15)
        torch.testing.assert_close(out, cold_out[8:], rtol=0, atol=0)
        assert torch.equal(ids, cold_ids[8:])
        torch.testing.assert_close(
            m.index_state(req, 15), m.index_state(3, 15), rtol=0, atol=0
        )
    for p in range(15, 20):
        cold = m.step(3, p, p + 1, decode=True)
        for req in (1, 2):
            torch.testing.assert_close(
                m.step(req, p, p + 1, decode=True), cold, rtol=0, atol=0
            )
            torch.testing.assert_close(
                m.index_state(req, p + 1), m.index_state(3, p + 1), rtol=0, atol=0
            )


def test_sparse_selection_and_physical_kv(layer):
    from sglang.srt.layers.attention.qsa.kernel import (
        average_pool_qsa_keys,
        qsa_sparse_attention_reference,
    )

    budget = 1024
    history = budget - 2
    # Reverse the page order so logical ids are unusable as physical slots.
    m = layer([list(range(130, 0, -1))], budget + 8)
    ids = torch.arange(history, device="mps")
    locs = m.table[1, :history].long()
    m.pool.set_kv_buffer(m.attn, locs, m.k[:history], m.v[:history])
    # Start from an aligned prefix with exact device-agnostic Core compression.
    _, raw, _ = m.indexer.project_qk(m.hidden[:history], ids)
    pooled = average_pool_qsa_keys(raw.reshape(-1, 2, 1, 16))
    keys = m.indexer.normalize_compressed_keys(pooled, ids[::2])
    m.pool.set_qsa_compressed_k_buffer(0, locs[::2] // 2, keys)
    for p in range(history, budget + 4):
        selected, output = m.step(1, p, p + 1, decode=True)
        # Independently recompute every key from projected input, including a
        # just-closed group, and attend in logical sequence order.
        pos = torch.arange(p + 1, device="mps")
        query, raw, _ = m.indexer.project_qk(m.hidden[: p + 1], pos)
        n = (p + 1) // 2
        pooled = average_pool_qsa_keys(raw[: 2 * n].reshape(-1, 2, 1, 16))
        keys = m.indexer.normalize_compressed_keys(pooled, pos[: 2 * n : 2])
        scores = (query[-1].float().cpu() @ keys[:, 0].float().cpu().T).relu().sum(0)
        blocks = torch.argsort(scores, descending=True, stable=True)[: budget // 2]
        logical = (2 * blocks[:, None] + torch.arange(2)).flatten()
        if (p + 1) % 2:
            logical = torch.cat((logical, torch.tensor([p])))
        valid = selected[0][selected[0] >= 0].long()
        torch.testing.assert_close(valid.sort().values, logical.sort().values)
        expected = qsa_sparse_attention_reference(
            m.q[p : p + 1].cpu(),
            m.k[: p + 1].cpu(),
            m.v[: p + 1].cpu(),
            logical[None],
            m.attn.scaling,
        )
        torch.testing.assert_close(
            output.reshape_as(expected), expected, rtol=0.008, atol=0.001
        )
        torch.testing.assert_close(
            m.index_state(1, p + 1)[0], keys.cpu(), rtol=0.008, atol=0.016
        )
        if p + 1 > budget + 1:
            assert valid.numel() < p + 1


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_packed_compressed_key_gather(device):
    from sglang.srt.layers.attention.qsa.kernel import gather_qsa_compressed_keys

    # A request with no complete groups sits between the two nonempty rows.
    table = torch.tensor(
        [[8, 9, 0, 0], [0, 0, 0, 0], [6, 7, 2, 3]], dtype=torch.int32, device=device
    )
    compressed = (
        torch.arange(6 * 8, dtype=torch.float32, device=device)
        .to(torch.bfloat16)
        .reshape(6, 1, 8)
    )
    cu_blocks = torch.tensor([0, 1, 1, 3], dtype=torch.int32, device=device)
    actual = gather_qsa_compressed_keys(compressed, table, cu_blocks, 3, 2, 2)
    torch.testing.assert_close(
        actual.cpu(), compressed.cpu()[[4, 3, 1]], rtol=0, atol=0
    )


def test_topk_breaks_cutoff_ties_by_logical_block_id():
    from sglang.srt.layers.attention.qsa.kernel import qsa_fast_topk

    # Entries outside [1, 6) must not participate in the ranking.
    scores = torch.tensor([[9, 0, 0, 2, 0, 0, 8]], dtype=torch.float32, device="mps")
    start = torch.tensor([1], device="mps")
    selected = qsa_fast_topk(scores, start, start + 5, topk=3)
    assert selected.tolist() == [[2, 0, 1]]


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
