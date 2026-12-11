"""aiter unified_attention attends the same sliding window as Triton extend.

A layer's ``sliding_window_size`` W is the look-back distance (models pass
``config.sliding_window - 1``), so each query attends W + 1 keys. The aiter
backend turns W into a unified_attention window with ``unified_window``; this
checks the result against ``extend_attention_fwd`` on a prompt longer than the
window, at the Gemma 4 sliding-layer shape (head_dim 256, window 1024 keys).
"""

import unittest

import torch

from sglang.kernels.ops.attention.extend_attention import extend_attention_fwd
from sglang.srt.layers.attention.aiter_backend import unified_window
from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd")
register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd-mi35x")

PAGE = 16


def _paged_problem(prefix_lens, extend_lens, h_kv, head_dim, device):
    """K/V for every token, laid out in contiguous 16-token pages per sequence."""
    seq_lens = [p + e for p, e in zip(prefix_lens, extend_lens)]
    pages = [(s + PAGE - 1) // PAGE for s in seq_lens]
    page_off = [sum(pages[:i]) for i in range(len(pages))]
    k_cache = torch.randn(sum(pages), PAGE, h_kv, head_dim, device=device).to(
        torch.bfloat16
    )
    v_cache = torch.randn_like(k_cache)
    block_table = torch.zeros(len(seq_lens), max(pages), dtype=torch.int32)
    for i, (off, n) in enumerate(zip(page_off, pages)):
        block_table[i, :n] = torch.arange(off, off + n, dtype=torch.int32)
    slots = [
        torch.arange(off * PAGE, off * PAGE + s, device=device)
        for off, s in zip(page_off, seq_lens)
    ]
    return seq_lens, k_cache, v_cache, block_table.to(device), slots


def _run_both(
    q, k_cache, v_cache, block_table, slots, prefix_lens, extend_lens, window
):
    device = q.device
    h_q, head_dim = q.shape[1], q.shape[2]
    h_kv = k_cache.shape[2]
    seq_lens = [p + e for p, e in zip(prefix_lens, extend_lens)]
    scale = head_dim**-0.5
    qo_indptr = torch.zeros(len(seq_lens) + 1, dtype=torch.int32, device=device)
    qo_indptr[1:] = torch.cumsum(torch.tensor(extend_lens, device=device), 0)

    k_flat = k_cache.view(-1, h_kv, head_dim)
    v_flat = v_cache.view(-1, h_kv, head_dim)
    ext_slots = torch.cat([s[p:] for s, p in zip(slots, prefix_lens)])
    kv_indices = torch.cat([s[:p] for s, p in zip(slots, prefix_lens)]).to(torch.int64)
    kv_indptr = torch.zeros_like(qo_indptr)
    kv_indptr[1:] = torch.cumsum(torch.tensor(prefix_lens, device=device), 0)
    o_triton = torch.empty_like(q)
    extend_attention_fwd(
        q,
        k_flat[ext_slots].contiguous(),
        v_flat[ext_slots].contiguous(),
        o_triton,
        k_flat,
        v_flat,
        qo_indptr,
        kv_indptr,
        kv_indices,
        None,
        True,
        None,
        max(extend_lens),
        1.0,
        1.0,
        sm_scale=scale,
        sliding_window_size=window,
    )

    from aiter.ops.triton.attention.unified_attention import unified_attention

    o_aiter = torch.empty_like(q)
    unified_attention(
        q=q,
        k=k_cache,
        v=v_cache,
        out=o_aiter,
        cu_seqlens_q=qo_indptr,
        max_seqlen_q=max(extend_lens),
        seqused_k=torch.tensor(seq_lens, dtype=torch.int64, device=device),
        max_seqlen_k=block_table.shape[1] * PAGE,
        softmax_scale=scale,
        causal=True,
        window_size=unified_window(window),
        block_table=block_table,
        softcap=0.0,
        q_descale=None,
        k_descale=None,
        v_descale=None,
    )
    return o_triton, o_aiter


@unittest.skipUnless(torch.cuda.is_available() and is_hip(), "ROCm GPU required")
class TestAiterUnifiedWindowParity(CustomTestCase):
    def test_gemma4_sliding_layer_matches_triton(self):
        # Gemma 4 sliding layers: head_dim 256, window 1024 (W = 1023); 31B is
        # 32 q / 16 kv heads, 26B-A4B 16 q / 8 kv heads.
        torch.manual_seed(0)
        prefix_lens, extend_lens = [2500, 1200, 0], [300, 64, 1500]
        for h_q, h_kv in ((32, 16), (16, 8)):
            with self.subTest(h_q=h_q, h_kv=h_kv):
                _, k_cache, v_cache, block_table, slots = _paged_problem(
                    prefix_lens, extend_lens, h_kv, 256, "cuda"
                )
                q = torch.randn(sum(extend_lens), h_q, 256, device="cuda").to(
                    torch.bfloat16
                )
                o_triton, o_aiter = _run_both(
                    q,
                    k_cache,
                    v_cache,
                    block_table,
                    slots,
                    prefix_lens,
                    extend_lens,
                    1023,
                )
                torch.testing.assert_close(o_aiter, o_triton, atol=2e-2, rtol=1e-2)

    def test_oldest_key_in_window_is_attended(self):
        # Zero queries weigh every key in the window equally. With V one-hot on
        # each sequence's oldest in-window key (position L - 1 - W), the output
        # is 1 / (W + 1) when that key is attended and 0 when it is dropped.
        window, h_q, h_kv, head_dim = 1023, 16, 8, 256
        prefix_lens, extend_lens = [2047, 1500, 1024], [1, 1, 1]
        seq_lens, k_cache, v_cache, block_table, slots = _paged_problem(
            prefix_lens, extend_lens, h_kv, head_dim, "cuda"
        )
        v_flat = v_cache.view(-1, h_kv, head_dim)
        v_flat.zero_()
        for s, n in zip(slots, seq_lens):
            v_flat[s[n - 1 - window]] = 1.0
        q = torch.zeros(len(seq_lens), h_q, head_dim, device="cuda").to(torch.bfloat16)
        o_triton, o_aiter = _run_both(
            q, k_cache, v_cache, block_table, slots, prefix_lens, extend_lens, window
        )
        expected = torch.full_like(o_triton, 1.0 / (window + 1))
        torch.testing.assert_close(o_triton, expected, atol=1e-5, rtol=1e-2)
        torch.testing.assert_close(o_aiter, expected, atol=1e-5, rtol=1e-2)


if __name__ == "__main__":
    unittest.main()
