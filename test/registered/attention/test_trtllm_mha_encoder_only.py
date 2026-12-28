"""Verify-window semantics of trtllm-gen for ENCODER_ONLY layers.

Two pins against a paged SDPA reference: the spec-decode call
(``q_len_per_req = L``) is causal inside the window (wrong for ENCODER_ONLY
layers, which need bidirectional attention), and the expanded formulation
(bs*L single-token rows, kv length = prefix + L) matches the full-window
reference -- what TRTLLMHAAttnBackend runs for ENCODER_ONLY layers on the
draft worker.

A third pin covers a sliding-window ENCODER_ONLY layer: the kernel takes one
window per call, counted back from the end of the KV, so each block position
takes its own call with its own window. While the KV is no longer than the
window, one shared window reads the same keys.
"""

import math
import unittest

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

# trtllm_mha kernels are sm100-only; run this kernel-unit test on Blackwell.
register_cuda_ci(est_time=24, stage="base-b", runner_config="4-gpu-b200")

DEVICE = "cuda"
PAGE_SIZE = 32
BS = 2
PREFIX = 40
L = 7
NUM_Q_HEADS = 8
NUM_KV_HEADS = 2
HEAD_DIM = 64
WINDOW_LEFT = 15


def _build_inputs(seed=3):
    torch.manual_seed(seed)
    dtype = torch.bfloat16
    seq_len = PREFIX + L
    pages_per_req = math.ceil(seq_len / PAGE_SIZE)
    num_pages = BS * pages_per_req + 1

    k_cache = torch.randn(
        num_pages, NUM_KV_HEADS, PAGE_SIZE, HEAD_DIM, dtype=dtype, device=DEVICE
    )
    v_cache = torch.randn(
        num_pages, NUM_KV_HEADS, PAGE_SIZE, HEAD_DIM, dtype=dtype, device=DEVICE
    )
    # Distinct page rows per request; page 0 left unused.
    block_tables = torch.arange(
        1, 1 + BS * pages_per_req, dtype=torch.int32, device=DEVICE
    ).view(BS, pages_per_req)
    q = torch.randn(BS * L, NUM_Q_HEADS, HEAD_DIM, dtype=dtype, device=DEVICE)
    workspace = torch.zeros(256 * 1024 * 1024, dtype=torch.uint8, device=DEVICE)
    return q, (k_cache, v_cache), block_tables, workspace


def _gather_kv(kv_cache, block_tables, req):
    k_cache, v_cache = kv_cache
    seq_len = PREFIX + L
    pages = block_tables[req].long()
    # [pages, kv_heads, page, dim] -> [kv_heads, pages*page, dim]
    k = k_cache[pages].permute(1, 0, 2, 3).reshape(NUM_KV_HEADS, -1, HEAD_DIM)
    v = v_cache[pages].permute(1, 0, 2, 3).reshape(NUM_KV_HEADS, -1, HEAD_DIM)
    return k[:, :seq_len], v[:, :seq_len]


def _sdpa_reference(q, kv_cache, block_tables, *, bidirectional, window_left=-1):
    """Per-request SDPA over the paged KV; the L query tokens sit at the last
    L positions. bidirectional=True lets every query see all prefix+L keys;
    False applies the verify-style causal mask (query i sees prefix+i+1).
    window_left >= 0 also hides the keys more than window_left before a query."""
    seq_len = PREFIX + L
    group = NUM_Q_HEADS // NUM_KV_HEADS
    outs = []
    for req in range(BS):
        k, v = _gather_kv(kv_cache, block_tables, req)
        k = k.repeat_interleave(group, dim=0).float()
        v = v.repeat_interleave(group, dim=0).float()
        qi = q.view(BS, L, NUM_Q_HEADS, HEAD_DIM)[req].permute(1, 0, 2).float()
        scores = torch.einsum("hqd,hkd->hqk", qi, k) / math.sqrt(HEAD_DIM)
        if not bidirectional:
            kv_pos = torch.arange(seq_len, device=DEVICE).view(1, 1, -1)
            q_pos = (PREFIX + torch.arange(L, device=DEVICE)).view(1, -1, 1)
            scores = scores.masked_fill(kv_pos > q_pos, float("-inf"))
        if window_left >= 0:
            kv_pos = torch.arange(seq_len, device=DEVICE).view(1, 1, -1)
            q_pos = (PREFIX + torch.arange(L, device=DEVICE)).view(1, -1, 1)
            scores = scores.masked_fill(kv_pos < q_pos - window_left, float("-inf"))
        out = torch.einsum("hqk,hkd->hqd", torch.softmax(scores, dim=-1), v)
        outs.append(out.permute(1, 0, 2))
    return torch.cat(outs, dim=0).to(q.dtype)


def _decode_single_token_rows(
    query, kv_cache, workspace, block_tables, seq_lens, window_left
):
    import flashinfer

    return flashinfer.decode.trtllm_batch_decode_with_kv_cache(
        query=query.contiguous(),
        kv_cache=kv_cache,
        workspace_buffer=workspace,
        block_tables=block_tables,
        seq_lens=seq_lens,
        max_seq_len=PREFIX + L,
        bmm1_scale=1.0 / math.sqrt(HEAD_DIM),
        bmm2_scale=1.0,
        window_left=window_left,
        out_dtype=torch.bfloat16,
        q_len_per_req=1,
    )


class TestTrtllmMhaEncoderOnlyVerify(CustomTestCase):
    def test_spec_decode_call_is_causal_in_window(self):
        import flashinfer

        q, kv_cache, block_tables, workspace = _build_inputs()
        seq_lens = torch.full((BS,), PREFIX + L, dtype=torch.int32, device=DEVICE)
        o = flashinfer.decode.trtllm_batch_decode_with_kv_cache(
            query=q,
            kv_cache=kv_cache,
            workspace_buffer=workspace,
            block_tables=block_tables,
            seq_lens=seq_lens,
            max_seq_len=PREFIX + L,
            bmm1_scale=1.0 / math.sqrt(HEAD_DIM),
            bmm2_scale=1.0,
            out_dtype=torch.bfloat16,
            q_len_per_req=L,
        )
        causal_ref = _sdpa_reference(q, kv_cache, block_tables, bidirectional=False)
        full_ref = _sdpa_reference(q, kv_cache, block_tables, bidirectional=True)
        torch.testing.assert_close(
            o.view(-1, NUM_Q_HEADS, HEAD_DIM).float(),
            causal_ref.float(),
            atol=2e-2,
            rtol=2e-2,
        )
        # And it is NOT full-window bidirectional attention (the two
        # references would only coincide if they degenerate).
        self.assertFalse(
            torch.allclose(causal_ref.float(), full_ref.float(), atol=2e-2, rtol=2e-2)
        )

    def test_expanded_rows_match_bidirectional_reference(self):
        import flashinfer

        q, kv_cache, block_tables, workspace = _build_inputs()
        row_map = torch.arange(BS * L, device=DEVICE) // L
        expanded_seq_lens = torch.full(
            (BS * L,), PREFIX + L, dtype=torch.int32, device=DEVICE
        )
        expanded_block_tables = block_tables[row_map].contiguous()
        o = flashinfer.decode.trtllm_batch_decode_with_kv_cache(
            query=q,
            kv_cache=kv_cache,
            workspace_buffer=workspace,
            block_tables=expanded_block_tables,
            seq_lens=expanded_seq_lens,
            max_seq_len=PREFIX + L,
            bmm1_scale=1.0 / math.sqrt(HEAD_DIM),
            bmm2_scale=1.0,
            out_dtype=torch.bfloat16,
            q_len_per_req=1,
        )
        full_ref = _sdpa_reference(q, kv_cache, block_tables, bidirectional=True)
        torch.testing.assert_close(
            o.view(-1, NUM_Q_HEADS, HEAD_DIM).float(),
            full_ref.float(),
            atol=2e-2,
            rtol=2e-2,
        )

    def test_per_position_calls_match_windowed_bidirectional_reference(self):
        q, kv_cache, block_tables, workspace = _build_inputs()
        seq_lens = torch.full((BS,), PREFIX + L, dtype=torch.int32, device=DEVICE)

        def decode(query, tables, lens, window_left):
            return _decode_single_token_rows(
                query, kv_cache, workspace, tables, lens, window_left
            )

        windowed_ref = _sdpa_reference(
            q, kv_cache, block_tables, bidirectional=True, window_left=WINDOW_LEFT
        )
        q_block = q.view(BS, L, NUM_Q_HEADS, HEAD_DIM)
        per_position = torch.stack(
            [
                decode(q_block[:, i], block_tables, seq_lens, WINDOW_LEFT + L - 1 - i)
                for i in range(L)
            ],
            dim=1,
        )
        torch.testing.assert_close(
            per_position.view(-1, NUM_Q_HEADS, HEAD_DIM).float(),
            windowed_ref.float(),
            atol=2e-2,
            rtol=2e-2,
        )

        # One shared window drops keys that the early block positions read.
        row_map = torch.arange(BS * L, device=DEVICE) // L
        shared_window = decode(
            q, block_tables[row_map].contiguous(), seq_lens[row_map], WINDOW_LEFT
        )
        self.assertFalse(
            torch.allclose(
                shared_window.view(-1, NUM_Q_HEADS, HEAD_DIM).float(),
                windowed_ref.float(),
                atol=2e-2,
                rtol=2e-2,
            )
        )

    def test_shared_window_matches_reference_while_kv_fits_the_window(self):
        q, kv_cache, block_tables, workspace = _build_inputs()
        seq_lens = torch.full((BS,), PREFIX + L, dtype=torch.int32, device=DEVICE)
        # The KV is window_left + 1 keys: no block position's window clips.
        window_left = PREFIX + L - 1
        row_map = torch.arange(BS * L, device=DEVICE) // L
        shared_window = _decode_single_token_rows(
            q,
            kv_cache,
            workspace,
            block_tables[row_map].contiguous(),
            seq_lens[row_map],
            window_left,
        )
        windowed_ref = _sdpa_reference(
            q, kv_cache, block_tables, bidirectional=True, window_left=window_left
        )
        torch.testing.assert_close(
            shared_window.view(-1, NUM_Q_HEADS, HEAD_DIM).float(),
            windowed_ref.float(),
            atol=2e-2,
            rtol=2e-2,
        )


if __name__ == "__main__":
    unittest.main()
