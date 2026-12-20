"""Zigzag prefill CP through the intel_xpu backend, with the kernel stubbed.

The real ZigzagCPStrategy drives xpu_backend._prefill_cp_attention.
Both of the rank's query halves run in one launch, each with that half's own
query offsets and KV length (not the batch's), against the full paged cache.
"""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

# Loaded before the patch.dict stub below, which unloads every module first
# imported inside it while their torch op registrations stay.
import sglang.srt.model_executor.forward_batch_info  # noqa: F401
from sglang.test.ci.ci_register import register_cpu_ci

with patch.dict(
    sys.modules,
    {
        module: MagicMock()
        for module in (
            "sgl_kernel",
            "sgl_kernel.flash_attn",
            "sgl_kernel.quantization",
            "sgl_kernel.scalar_type",
        )
    },
):
    from sglang.srt.layers.attention import xpu_backend
    from sglang.srt.layers.cp.zigzag import ZigzagCPStrategy


register_cpu_ci(est_time=5, suite="base-a-test-cpu")

HQ, D = 2, 4


def _layer():
    return SimpleNamespace(
        tp_q_head_num=HQ, head_dim=D, v_head_dim=D, scaling=0.5, logit_cap=0.0
    )


def _forward_batch(prev_tokens, next_tokens):
    i32 = lambda values: torch.tensor(values, dtype=torch.int32)
    return SimpleNamespace(
        attn_cp_metadata=SimpleNamespace(
            total_q_prev_tokens=prev_tokens,
            total_q_next_tokens=next_tokens,
            cu_seqlens_q_prev_tensor=i32([0, prev_tokens]),
            kv_len_prev_tensor=i32([10]),
            max_seqlen_q_prev=prev_tokens,
            cu_seqlens_q_next_tensor=i32([0, next_tokens]),
            kv_len_next_tensor=i32([16]),
            max_seqlen_q_next=next_tokens,
            cu_seqlens_q_combined_tensor=i32(
                [0, prev_tokens, prev_tokens + next_tokens]
            ),
            kv_len_combined_tensor=i32([10, 16]),
            cu_seqlens_kv_combined_tensor=i32([0, 10, 26]),
            max_seqlen_q_combined=max(prev_tokens, next_tokens),
        )
    )


class TestXpuPrefillCpAttention(unittest.TestCase):
    def setUp(self):
        self.calls = []

        def fake_kernel(**kwargs):
            self.calls.append(kwargs)
            # Tag each batch entry's rows with its KV length to check the order.
            out = torch.empty_like(kwargs["q"])
            cu = kwargs["cu_seqlens_q"].tolist()
            for i, kv_len in enumerate(kwargs["cache_seqlens"].tolist()):
                out[cu[i] : cu[i + 1]] = float(kv_len)
            return out

        patcher = patch.multiple(
            xpu_backend,
            flash_attn_with_kvcache=fake_kernel,
            get_cp_strategy=lambda: ZigzagCPStrategy(cp_size=2),
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def _run(self, *, unsupported=False, causal=True, padded_rows=1):
        prev, nxt = 3, 2
        q = torch.randn(prev + nxt + padded_rows, HQ * D)
        page_table = torch.arange(8, dtype=torch.int32).view(1, 8)
        # Patched through the module object: an earlier test's sys.modules stub
        # can leave a second import pointing at a fresh copy of xpu_backend.
        out = xpu_backend._prefill_cp_attention(
            q=q,
            layer=_layer(),
            forward_batch=_forward_batch(prev, nxt),
            key_cache="k_cache",
            value_cache="v_cache",
            zigzag_page_table=torch.cat((page_table, page_table), dim=0),
            causal=causal,
            window_size=(-1, -1),
            unsupported=unsupported,
            kwargs={"num_splits": 1},
            device=torch.device("cpu"),
        )
        return q, page_table, out

    def test_both_halves_attend_in_one_launch_with_their_own_lengths(self):
        q, page_table, out = self._run()
        self.assertEqual(len(self.calls), 1)
        (call,) = self.calls
        self.assertEqual(call["cu_seqlens_q"].tolist(), [0, 3, 5])
        self.assertEqual(call["cache_seqlens"].tolist(), [10, 16])
        self.assertEqual(call["max_seqlen_q"], 3)
        # The request's page row repeats once per half.
        self.assertTrue(torch.equal(call["page_table"], page_table.repeat(2, 1)))
        self.assertEqual(call["k_cache"], "k_cache")
        self.assertTrue(call["causal"])
        self.assertEqual(call["num_splits"], 1)
        # Halves in order, padding rows zeroed, heads flattened back.
        self.assertEqual(out.shape, (6, HQ * D))
        self.assertEqual(out[:, 0].tolist(), [10.0] * 3 + [16.0] * 2 + [0.0])

    def test_rank_major_kv_rows_land_in_their_own_slots(self):
        """The gathered K/V is stored without reordering: each rank's rows,
        including its padding, must land in the slot of the token they hold."""
        # One request of 9 tokens in zigzag blocks [3, 2, 2, 2]: rank 0 holds
        # blocks 0 and 3 (5 rows), rank 1 blocks 1 and 2 (4 rows plus 1 padding).
        blocks = [list(range(0, 3)), list(range(3, 5)), [5, 6], [7, 8]]
        rank_rows = [blocks[0] + blocks[3], blocks[1] + blocks[2]]
        forward_batch = SimpleNamespace(
            attn_cp_metadata=SimpleNamespace(
                per_rank_actual_token=[5, 4],
                per_rank_logical_token=None,
                reverse_split_len=[3, 2, 2, 2],
                cp_reverse_index=[0, 2, 3, 1],
            )
        )
        loc = torch.arange(100, 109)
        write_loc = ZigzagCPStrategy(cp_size=2).rank_major_write_loc(
            forward_batch, loc, pad_slot=0
        )
        gathered_tokens = rank_rows[0] + rank_rows[1] + [-1]
        self.assertEqual(len(write_loc), len(gathered_tokens))
        for slot, token in zip(write_loc.tolist(), gathered_tokens):
            self.assertEqual(slot, 0 if token < 0 else loc[token].item())

    def test_unsupported_attention_kinds_are_refused(self):
        with self.assertRaisesRegex(NotImplementedError, "plain causal dense"):
            self._run(unsupported=True)
        self.assertEqual(self.calls, [])

    def test_non_causal_layers_are_refused(self):
        """Encoder-only and bidirectional layers are non-causal; the zigzag split
        bounds each half's KV to its causal prefix, so they must not run under CP."""
        with self.assertRaisesRegex(NotImplementedError, "plain causal dense"):
            self._run(causal=False)
        self.assertEqual(self.calls, [])

    def test_model_splitting_heads_by_full_tp_is_refused(self):
        """Llama splits KV heads by the full TP size, so under CP each rank's K/V
        has fewer heads than the attention-TP-sized pool and the store crashed
        with a bare reshape error."""
        check = xpu_backend._check_cp_kv_heads
        check(SimpleNamespace(layer_id=0, tp_k_head_num=8), pool_kv_heads=8)
        with self.assertRaisesRegex(ValueError, "splits attention heads by the full"):
            check(SimpleNamespace(layer_id=3, tp_k_head_num=4), pool_kv_heads=8)

    def test_model_splitting_heads_by_full_tp_is_refused_at_startup(self):
        """The backend checks every decoder layer at construction, so the server
        fails at startup instead of on its first CP prefill."""

        class FakeAttention(torch.nn.Module):
            def __init__(self, layer_id, kv_heads, cross=False):
                super().__init__()
                self.layer_id = layer_id
                self.tp_k_head_num = kv_heads
                self.is_cross_attention = cross
                self.attn_type = xpu_backend.AttentionType.DECODER

        def runner(*layers):
            return SimpleNamespace(model=torch.nn.ModuleList(layers))

        check = xpu_backend._check_cp_kv_heads_for_model
        with patch.object(xpu_backend, "RadixAttention", FakeAttention):
            check(runner(FakeAttention(0, 8), FakeAttention(1, 4, cross=True)), 8)
            check(SimpleNamespace(model=None), 8)
            with self.assertRaisesRegex(ValueError, "layer 1 produces 4"):
                check(runner(FakeAttention(0, 8), FakeAttention(1, 4)), 8)


if __name__ == "__main__":
    unittest.main()
