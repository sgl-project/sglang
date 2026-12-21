"""SDSA sparse attention (indexer -> top-k page-table transform -> token-sparse
MQA on FlashInfer) vs a PyTorch reference of the indexer and attention."""

import math
import types
import unittest
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="extra-b", runner_config="4-gpu-b200")


def _has_sdsa() -> bool:
    if not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10):
        return False
    try:
        import flashinfer.sdsa  # noqa: F401
    except ImportError:
        return False
    return True


HEADS, HEAD_DIM, INDEX_DIM, TOPK, PAGE = 16, 256, 128, 2048, 64
_SDSA = "sglang.srt.layers.attention.sdsa_backend"
_DSA_DCP = "sglang.srt.layers.attention.dsa.dsa_dcp_sharded"


@unittest.skipUnless(_has_sdsa(), "needs SM100 and FlashInfer >= 0.7.4 (sdsa)")
class TestSdsaSparseAttention(CustomTestCase):
    def setUp(self):
        from sglang.srt.layers.attention.sdsa_backend import SdsaAttnBackend, SdsaRows

        torch.manual_seed(0)
        self.rows_cls = SdsaRows
        # Request lengths around index_topk: below, at, just above and well above.
        self.lens = [1, 100, 2048, 2049, 3000]
        num_pages = sum(-(-n // PAGE) for n in self.lens) + 1
        slots = num_pages * PAGE
        self.k = torch.randn(slots, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
        self.v = torch.randn(slots, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
        self.index_k = torch.randn(
            slots, INDEX_DIM, device="cuda", dtype=torch.bfloat16
        )
        width = -(-max(self.lens) // PAGE) * PAGE
        # Whole pages per request in a shuffled order, slot 0's page unused.
        pages = (torch.randperm(num_pages - 1) + 1).tolist()
        # The batch's requests sit at shuffled rows of a larger pool.
        self.pool_rows = [5, 0, 3, 6, 1]
        self.req_to_token = torch.zeros(7, width, dtype=torch.int32, device="cuda")
        for row, n in zip(self.pool_rows, self.lens):
            own = torch.tensor([pages.pop() for _ in range(-(-n // PAGE))])
            toks = (own[:, None] * PAGE + torch.arange(PAGE)).reshape(-1)[:n]
            self.req_to_token[row, :n] = toks.to(torch.int32)

        backend = SdsaAttnBackend.__new__(SdsaAttnBackend)
        backend.data_type = torch.bfloat16
        backend.dcp_size = 1
        backend.index_topk = TOPK
        backend.req_to_token = self.req_to_token
        backend.score_width = width
        backend.workspace_buffer = torch.zeros(
            256 << 20, dtype=torch.uint8, device="cuda"
        )
        # kv_layers reads the pool's layer router.
        backend.token_to_kv_pool = types.SimpleNamespace(
            layer_router=types.SimpleNamespace(
                read=lambda layer_id: types.SimpleNamespace(kv=lambda: (self.k, self.v))
            )
        )
        backend.index_pool = types.SimpleNamespace(
            get_index_k_buffer=lambda layer_id: self.index_k
        )
        self.backend = backend
        self.layer = types.SimpleNamespace(
            layer_id=0,
            tp_q_head_num=HEADS,
            head_dim=HEAD_DIM,
            scaling=1 / math.sqrt(HEAD_DIM),
        )

    def _reference(self, q, index_q, request, context_len):
        slots = self.req_to_token[self.pool_rows[request], :context_len].long()
        scores = index_q.float() @ self.index_k[slots].float().T
        keep = slots[scores.topk(min(TOPK, context_len)).indices]
        if self.backend.data_type == torch.float8_e4m3fn:
            q = q.to(torch.float8_e4m3fn)
        attn = torch.softmax(
            q.float() @ self.k[keep].float().T / math.sqrt(HEAD_DIM), dim=-1
        )
        return attn @ self.v[keep].float()

    def _use_fp8_cache(self):
        self.k = self.k.to(torch.float8_e4m3fn)
        self.v = self.v.to(torch.float8_e4m3fn)
        self.backend.data_type = torch.float8_e4m3fn

    def _check(self, requests, context_lens, tol=2e-2):
        rows = len(requests)
        q = torch.randn(rows, HEADS * HEAD_DIM, device="cuda", dtype=torch.bfloat16)
        index_q = torch.randn(rows, INDEX_DIM, device="cuda", dtype=torch.bfloat16)
        sdsa_rows = self.rows_cls(
            requests=torch.tensor(requests, dtype=torch.int32, device="cuda"),
            context_lens=torch.tensor(context_lens, dtype=torch.int32, device="cuda"),
        )
        batch = types.SimpleNamespace(
            req_pool_indices=torch.tensor(self.pool_rows, device="cuda")
        )
        out = self.backend._sparse_attention(q, self.layer, batch, index_q, sdsa_rows)
        self.assertEqual(out.dtype, torch.bfloat16)
        for i, (r, n) in enumerate(zip(requests, context_lens)):
            ref = self._reference(q[i].view(HEADS, HEAD_DIM), index_q[i], r, n)
            err = (out[i].float().view(HEADS, HEAD_DIM) - ref).norm() / ref.norm()
            self.assertLess(err.item(), tol, f"row {i} (request {r}, {n} keys)")

    def test_decode_rows(self):
        self._check(list(range(len(self.lens))), self.lens)

    def test_extend_rows_in_score_chunks(self):
        # Several causal rows per request; a tiny score budget forces one row
        # per chunk, so every chunk boundary is crossed.
        requests = [0, 2, 2, 3, 3, 4, 4, 4]
        context_lens = [1, 2047, 2048, 2048, 2049, 1, 2500, 3000]
        with patch("sglang.srt.layers.attention.sdsa_backend._SCORE_CHUNK_BYTES", 1):
            self._check(requests, context_lens)

    def test_fp8_kv_cache(self):
        # The query is cast to the cache's E4M3; the output stays BF16. The
        # kernel also rounds the probabilities to E4M3, hence the wider bound.
        self._use_fp8_cache()
        self._check(list(range(len(self.lens))), self.lens, tol=5e-2)

    def test_dcp_partials_merge_to_the_unsharded_output(self):
        # Each simulated DCP rank holds the keys with slot % world == rank at row
        # slot // world and attends with all heads; only the exchange is replaced.
        from sglang.kernels.ops.attention.dcp_kernels import dcp_lse_combine_triton

        world, rows = 4, len(self.lens)
        local_heads = HEADS // world
        q = torch.randn(rows, HEADS * HEAD_DIM, device="cuda", dtype=torch.bfloat16)
        index_q = torch.randn(rows, INDEX_DIM, device="cuda", dtype=torch.bfloat16)
        sdsa_rows = self.rows_cls(
            requests=torch.arange(rows, dtype=torch.int32, device="cuda"),
            context_lens=torch.tensor(self.lens, dtype=torch.int32, device="cuda"),
        )
        batch = types.SimpleNamespace(
            req_pool_indices=torch.tensor(self.pool_rows, device="cuda")
        )
        expected = self.backend._sparse_attention(
            q, self.layer, batch, index_q, sdsa_rows
        )

        partials, lses = [], []

        def keep_partials(o, lse, group, **kwargs):
            self.assertFalse(kwargs["is_lse_base_on_e"])
            partials.append(o.clone())
            lses.append(lse.clone())
            return o[:, :local_heads]

        full_k, full_v = self.k, self.v
        self.backend.dcp_size = world
        self.layer.tp_q_head_num = local_heads
        group = types.SimpleNamespace(
            all_gather=lambda x, dim: q.view(rows, HEADS, HEAD_DIM)
        )
        for rank in range(world):
            self.k, self.v = full_k[rank::world], full_v[rank::world]
            rank_view = types.SimpleNamespace(
                dcp_group=group,
                dcp_comm_backend="a2a",
                attn_dcp_size=world,
                attn_dcp_rank=rank,
            )
            with (
                patch(f"{_SDSA}.get_parallel", return_value=rank_view),
                patch(f"{_DSA_DCP}.get_parallel", return_value=rank_view),
                patch("sglang.srt.layers.dcp.dcp_a2a_lse_reduce", keep_partials),
            ):
                q_local = q[:, rank * local_heads * HEAD_DIM :][
                    :, : local_heads * HEAD_DIM
                ]
                self.backend._sparse_attention(
                    q_local, self.layer, batch, index_q, sdsa_rows
                )
        # Every rank's heads in the same (all-heads) order, as the reduce sees them.
        merged, _ = dcp_lse_combine_triton(
            torch.stack(partials), torch.stack(lses), is_lse_base_on_e=False
        )
        self.assertTrue(torch.isfinite(merged).all())
        err = (merged.reshape(rows, -1).float() - expected.float()).norm() / (
            expected.float().norm()
        )
        self.assertLess(err.item(), 2e-2)


if __name__ == "__main__":
    unittest.main()
