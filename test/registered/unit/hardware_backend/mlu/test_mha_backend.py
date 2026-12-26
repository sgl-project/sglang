"""Eager MLU paged GQA, cached prefixes, mixed batches and rejected features."""

import unittest
from contextlib import ExitStack
from functools import partial
from itertools import product
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
import torch_mlu_ops

from sglang.kernels.ops.speculative.spec_tree import TreeMaskMode
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.mlu.attention.mha_backend import MLUMHABackend
from sglang.srt.hardware_backend.mlu.attention.multi_step_backend import (
    MLUMultiStepDraftBackend,
)
from sglang.srt.hardware_backend.mlu.memory_pool import MLUMHATokenToKVPool
from sglang.srt.layers.radix_attention import AttentionType, RadixAttention
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.srt.speculative.eagle_worker_common import build_eagle_verify_input
from sglang.test.ci.ci_register import register_mlu_ci
from sglang.test.mlu.kernels.attention import (
    check_mlu_attention_graph_replay,
    check_mlu_speculative_dp_padding,
)
from sglang.test.test_utils import CustomTestCase

register_mlu_ci(est_time=60, suite="extra-test-1-mlu")


class TestMLUMHABackend(CustomTestCase):
    def setUp(self):
        super().setUp()
        stack = ExitStack()
        self.addCleanup(stack.close)
        # These tests construct MHA pools without platform configuration.
        stack.enter_context(envs.SGLANG_USE_HND_KVCACHE.override(True))
        torch.manual_seed(42)

    def _create_fixture(
        self,
        mode,
        query_lens,
        mixed_prefill_reqs=None,
        context_len=128,
        *,
        page_size=16,
        cache_dtype=torch.bfloat16,
        input_dtype=torch.bfloat16,
        num_q_heads=8,
        is_draft_worker=False,
    ):
        pool = MLUMHATokenToKVPool(
            size=256,
            page_size=page_size,
            dtype=cache_dtype,
            head_num=2,
            head_dim=128,
            layer_num=1,
            device="mlu",
            enable_memory_saver=False,
        )
        req_to_token = torch.zeros(2, 128, device="mlu", dtype=torch.int32)
        # Keep the same non-contiguous 16-token spans for both page sizes.
        for i, pages in enumerate(((1, 5), (3, 7, 10))):
            req_to_token[i, : 16 * len(pages)] = torch.cat(
                [torch.arange(p * 16, (p + 1) * 16, device="mlu") for p in pages]
            )
        layer = RadixAttention(
            num_heads=num_q_heads,
            head_dim=128,
            scaling=128**-0.5,
            num_kv_heads=2,
            layer_id=0,
            v_head_dim=128,
        )
        backend = MLUMHABackend(
            NS(
                device="mlu",
                is_draft_worker=is_draft_worker,
                model=layer,
                page_size=page_size,
                model_config=NS(context_len=context_len),
                req_to_token_pool=NS(req_to_token=req_to_token),
                token_to_kv_pool=pool,
                kv_cache_dtype=cache_dtype,
            )
        )
        kv_lens = [21, 35]
        k = torch.randn(sum(kv_lens), 2, 128, device="mlu", dtype=input_dtype)
        v = torch.randn_like(k)
        loc = torch.cat(
            [
                req_to_token[i, kv_len - query_len : kv_len]
                for i, (kv_len, query_len) in enumerate(zip(kv_lens, query_lens))
            ]
        )
        kv_indices = torch.cat(
            [req_to_token[i, :length] for i, length in enumerate(kv_lens)]
        )
        pool.set_kv_buffer(layer, kv_indices, k, v)
        # Leave only historical KV in the fixture: forward must write current tokens.
        empty = torch.zeros(sum(query_lens), 2, 128, device="mlu", dtype=k.dtype)
        pool.set_kv_buffer(layer, loc, empty, empty)
        forward_batch = NS(
            batch_size=2,
            req_pool_indices=torch.arange(2, device="mlu"),
            seq_lens=torch.tensor(kv_lens, device="mlu"),
            seq_lens_cpu=torch.tensor(kv_lens),
            seq_lens_sum=sum(kv_lens),
            extend_seq_lens=torch.tensor(query_lens, device="mlu"),
            extend_seq_lens_cpu=query_lens,
            extend_prefix_lens_cpu=[
                kv_len - query_len for kv_len, query_len in zip(kv_lens, query_lens)
            ],
            mixed_prefill_reqs=mixed_prefill_reqs,
            forward_mode=mode,
            ragged_verify_layout=None,
            out_cache_loc=loc,
            _attn_output=None,
        )
        forward_batch.spec_info = NS(num_tokens_per_req=query_lens[0])
        if mode.is_target_verify():
            forward_batch.seq_lens -= query_lens[0]
            forward_batch.seq_lens_cpu -= query_lens[0]
        backend.init_forward_metadata(forward_batch)
        q = torch.randn(sum(query_lens), num_q_heads, 128, device="mlu", dtype=k.dtype)
        current_k, current_v = (
            torch.cat(
                [
                    chunk[-length:]
                    for chunk, length in zip(tensor.split(kv_lens), query_lens)
                ]
            )
            for tensor in (k, v)
        )
        return NS(
            backend=backend,
            layer=layer,
            forward_batch=forward_batch,
            q=q,
            k=k,
            v=v,
            current_k=current_k,
            current_v=current_v,
        )

    def _check_attention(
        self,
        mode,
        query_lens,
        mixed_prefill_reqs,
        window=-1,
        context_len=48,
        *,
        page_size=16,
        cache_dtype=torch.bfloat16,
        input_dtype=torch.bfloat16,
        num_q_heads=8,
    ):
        # Create the backend, batch, and input tensors.
        fixture = self._create_fixture(
            mode,
            query_lens,
            mixed_prefill_reqs,
            context_len,
            page_size=page_size,
            cache_dtype=cache_dtype,
            input_dtype=input_dtype,
            num_q_heads=num_q_heads,
        )
        fixture.layer.sliding_window_size = window

        # Compute causal GQA outputs and LSE on CPU for each request.
        expected_outputs, expected_lses = [], []
        heads_per_kv = fixture.q.shape[1] // fixture.k.shape[1]
        kv_lens = fixture.forward_batch.seq_lens_cpu.tolist()
        if mode.is_target_verify():
            kv_lens = [length + query_lens[0] for length in kv_lens]
        for q, k, v in zip(
            fixture.q.cpu().float().split(query_lens),
            fixture.k.cpu().float().split(kv_lens),
            fixture.v.cpu().float().split(kv_lens),
        ):
            query_len, kv_len = q.shape[0], k.shape[0]
            q = q.transpose(0, 1)
            k = k.repeat_interleave(heads_per_kv, 1).transpose(0, 1)
            v = v.repeat_interleave(heads_per_kv, 1).transpose(0, 1)
            scores = q @ k.transpose(-1, -2) * fixture.layer.scaling
            key_positions = torch.arange(kv_len)[None, :]
            query_positions = torch.arange(kv_len - query_len, kv_len)[:, None]
            mask = key_positions > query_positions
            if window >= 0:
                mask |= key_positions < query_positions - window
            scores = scores.masked_fill(mask, float("-inf"))
            expected_outputs.append((scores.softmax(-1) @ v).transpose(0, 1))
            expected_lses.append(scores.logsumexp(-1).transpose(0, 1))
        expected = torch.cat(expected_outputs)
        expected_lse = torch.cat(expected_lses)

        # Run the public forward entry, then reuse the populated cache without K/V.
        forward = partial(
            fixture.backend.forward,
            q=fixture.q,
            layer=fixture.layer,
            forward_batch=fixture.forward_batch,
        )
        actual = forward(k=fixture.current_k, v=fixture.current_v)
        cached = forward(k=None, v=None, save_kv_cache=False)
        with_lse, lse = forward(k=None, v=None, save_kv_cache=False, return_lse=True)

        # Compare outputs, cache reuse, and LSE against the CPU reference.
        torch.testing.assert_close(
            actual.cpu().float(),
            expected.flatten(1),
            rtol=3e-2,
            atol=3e-2,
        )
        torch.testing.assert_close(cached, actual, rtol=3e-2, atol=3e-2)
        torch.testing.assert_close(with_lse, actual, rtol=3e-2, atol=3e-2)
        self.assertEqual(lse.shape, expected_lse.shape)
        self.assertEqual(lse.dtype, torch.float32)
        lse_tol = 3e-2 if cache_dtype == torch.int8 else 1e-3
        torch.testing.assert_close(lse.cpu(), expected_lse, rtol=lse_tol, atol=lse_tol)

    def test_int8_paged_gqa(self):
        cases = (
            (ForwardMode.EXTEND, [21, 35], None),  # No cached prefixes.
            (ForwardMode.EXTEND, [2, 3], None),  # Both requests have cached prefixes.
            (ForwardMode.EXTEND, [21, 3], None),  # Only one request has a prefix.
            (ForwardMode.DECODE, [1, 1], None),  # One decode token per request.
            (ForwardMode.MIXED, [2, 1], 1),  # Cached-prefix prefill plus decode.
        )
        for dtype, (mode, query_lens, count) in product(
            (torch.bfloat16, torch.float16), cases
        ):
            with self.subTest(dtype=dtype, mode=mode, query_lens=query_lens):
                self._check_attention(
                    mode,
                    query_lens,
                    count,
                    cache_dtype=torch.int8,
                    input_dtype=dtype,
                )

    def test_int8_prefill_groups_reuse_workspace(self):
        f = self._create_fixture(ForwardMode.EXTEND, [2, 3], cache_dtype=torch.int8)
        forward = partial(
            f.backend.forward,
            q=f.q,
            layer=f.layer,
            forward_batch=f.forward_batch,
            return_lse=True,
        )
        expected, expected_lse = forward(k=f.current_k, v=f.current_v)

        # Each request fits individually, but their 56 KV rows need two groups.
        f.backend.dequant_workspace_size = 35
        f.backend.init_forward_metadata(f.forward_batch)
        with patch.object(
            torch_mlu_ops,
            "dequant_from_paged_cache",
            wraps=torch_mlu_ops.dequant_from_paged_cache,
        ) as dequant:
            actual, lse = forward(k=None, v=None, save_kv_cache=False)

        # Verify both calls use the same K/V buffers and keep each request intact.
        k_buf, v_buf = f.backend.token_to_kv_pool.get_dequant_workspace()
        self.assertEqual(dequant.call_count, 2)
        for call, rows in zip(dequant.call_args_list, (21, 35)):
            self.assertEqual(call.kwargs["key"].shape[0], rows)
            self.assertEqual(call.kwargs["key"].data_ptr(), k_buf.data_ptr())
            self.assertEqual(call.kwargs["value"].data_ptr(), v_buf.data_ptr())

        # Verify that splitting at request boundaries preserves output and LSE order.
        torch.testing.assert_close(actual, expected, atol=3e-3, rtol=1e-3)
        torch.testing.assert_close(lse, expected_lse, atol=3e-3, rtol=1e-3)

    def test_chain_verify_input_across_pages(self):
        """Reordered requests must keep their verify positions and paged KV slots."""
        width = 4
        fixture = self._create_fixture(ForwardMode.TARGET_VERIFY, [width, width])
        backend, batch = fixture.backend, fixture.forward_batch
        batch.req_to_token_pool = NS(req_to_token=backend.req_to_token)
        batch.seq_lens_sum = None
        batch.multimodal_inputs = [None, None]
        worker = NS(
            model_runner=NS(attn_backend=backend, model_config=NS(model_is_mrope=True))
        )
        bonus = torch.tensor([10, 20], device="mlu")
        draft = torch.tensor([[11, 12, 13], [21, 22, 23]], device="mlu")
        parents = torch.tensor([[-1, 0, 1]] * 2, device="mlu")
        selected = torch.tensor([[0, 1, 2]] * 2, device="mlu")
        with get_context().override_server_args(
            speculative_eagle_topk=1, speculative_num_draft_tokens=width
        ):
            for rows in ([0, 1], [1, 0]):
                batch.req_pool_indices = torch.tensor(rows, device="mlu")
                batch.seq_lens = batch.seq_lens_cpu[rows].to("mlu")
                info = build_eagle_verify_input(
                    batch,
                    NS(bonus_tokens=bonus),
                    parents,
                    selected,
                    draft,
                    None,
                    target_worker=worker,
                    topk=1,
                    num_steps=3,
                    num_draft_tokens=width,
                    tree_mask_mode=TreeMaskMode.FULL_MASK,
                    device="mlu",
                )
                triangle = torch.ones(width, width, dtype=torch.bool).tril()
                torch.testing.assert_close(
                    info.custom_mask.cpu().view(2, width, width),
                    triangle.expand(2, -1, -1),
                )
                positions = (
                    batch.seq_lens_cpu[rows, None] + torch.arange(width)
                ).flatten()
                torch.testing.assert_close(info.positions.cpu(), positions)
                torch.testing.assert_close(
                    info.prepared_mrope_positions.cpu(), positions.expand(3, -1)
                )
                self.assertEqual(
                    info.prepared_out_cache_loc.tolist(),
                    batch.out_cache_loc.view(2, width)[rows].flatten().tolist(),
                )
                self.assertEqual(
                    info.draft_token.tolist(), [10, 11, 12, 13, 20, 21, 22, 23]
                )

    def test_paged_gqa(self):
        for mode, query_lens, count in (
            (ForwardMode.EXTEND, [21, 35], None),  # No cached prefixes.
            (ForwardMode.EXTEND, [2, 3], None),  # Both requests have cached prefixes.
            (ForwardMode.EXTEND, [21, 3], None),  # Only one request has a prefix.
            (ForwardMode.DECODE, [1, 1], None),  # One decode token per request.
            (ForwardMode.MIXED, [2, 3], 2),  # All requests are prefill.
            (ForwardMode.MIXED, [2, 1], 1),  # Cached-prefix prefill plus decode.
            (ForwardMode.MIXED, [21, 1], 1),  # Uncached prefill plus decode.
            (ForwardMode.MIXED, [1, 1], 1),  # One-token prefill plus decode.
            (ForwardMode.MIXED, [1, 1], 0),  # All requests are decode.
        ):
            with self.subTest(mode=mode, query_lens=query_lens, count=count):
                self._check_attention(mode, query_lens, count)

    def test_cached_prefill_with_single_token_pages(self):
        """Verify cached prefill with single-token pages in extend and mixed batches."""
        for mode, query_lens, count in (
            (ForwardMode.EXTEND, [2, 3], None),
            (ForwardMode.MIXED, [2, 1], 1),
        ):
            with self.subTest(mode=mode):
                self._check_attention(mode, query_lens, count, page_size=1)

    def test_sliding_window(self):
        """Each query must include its own left window boundary."""
        for mode, query_lens, count in (
            (ForwardMode.MIXED, [2, 1], 1),
            (ForwardMode.TARGET_VERIFY, [4, 4], None),
        ):
            with self.subTest(mode=mode):
                self._check_attention(mode, query_lens, count, window=8)

    def test_speculative_dp_padding(self):
        for mode, width, heads in (
            (ForwardMode.DECODE, 1, 8),
            (ForwardMode.DRAFT_EXTEND_V2, 4, 8),
            (ForwardMode.TARGET_VERIFY, 3, 8),
            (ForwardMode.TARGET_VERIFY, 5, 128),  # Per-token verify fallback.
        ):
            with self.subTest(mode=mode, width=width):
                fixture = self._create_fixture(
                    mode,
                    [width, width],
                    num_q_heads=heads,
                    is_draft_worker=not mode.is_target_verify(),
                )
                check_mlu_speculative_dp_padding(
                    fixture, fixture.current_k, fixture.current_v
                )

    def test_speculative_graph_replay(self):
        """Graph replay must match eager attention with updated lengths and queries."""
        for mode, width, heads in (
            (ForwardMode.DECODE, 1, 8),
            (ForwardMode.TARGET_VERIFY, 4, 128),
            (ForwardMode.TARGET_VERIFY, 5, 128),
            (ForwardMode.DRAFT_EXTEND_V2, 4, 8),
        ):
            with self.subTest(mode=mode, width=width):
                fixture = self._create_fixture(mode, [width, width], num_q_heads=heads)
                check_mlu_attention_graph_replay(fixture, fixture.k, fixture.v)

    def test_graph_page_table_replay(self):
        pages = torch.tensor([[3, 7, 2], [5, 1, 4]], dtype=torch.int32, device="mlu")
        for page_size in (16, 24):
            with self.subTest(page_size=page_size):
                req_to_token = (
                    pages[:, :, None] * page_size
                    + torch.arange(page_size, device="mlu", dtype=torch.int32)
                ).flatten(1)
                runner = NS(
                    device="mlu",
                    is_draft_worker=True,
                    use_mla_backend=False,
                    page_size=page_size,
                    req_to_token_pool=NS(
                        req_to_token=req_to_token, row_width=req_to_token.shape[1]
                    ),
                    token_to_kv_pool=None,
                    kv_cache_dtype=torch.bfloat16,
                )
                backend = MLUMultiStepDraftBackend(
                    runner, topk=1, speculative_num_steps=4
                )
                batch = NS(
                    forward_mode=ForwardMode.DECODE,
                    batch_size=1,
                    req_pool_indices=torch.zeros(1, device="mlu", dtype=torch.int64),
                    seq_lens=torch.ones(1, device="mlu", dtype=torch.int64),
                )
                backend.init_cuda_graph_state(max_bs=1, max_num_tokens=1)
                backend.init_forward_metadata_out_graph(batch, in_capture=True)
                table = backend.attn_backends[-1].forward_metadata.block_tables
                table.fill_(-1)
                backend.init_forward_metadata_in_graph(batch)
                torch.mlu.synchronize()
                graph = torch.mlu.MLUGraph()
                with torch.mlu.graph(graph):
                    backend.init_forward_metadata_in_graph(batch)

                for req, count in ((1, 2), (0, 3)):
                    batch.req_pool_indices.fill_(req)
                    # Only the third draft forward crosses the page boundary.
                    batch.seq_lens.fill_((count - 1) * page_size - 2)
                    graph.replay()
                    torch.testing.assert_close(table[0, :count], pages[req, :count])

    def test_speculative_context_headroom(self):
        # Context=32, but a valid prefix=27 plus eight verify tokens needs
        # three pages. Draft decode and draft extend must retain them too.
        for mode, width, num_q_heads in (
            (ForwardMode.TARGET_VERIFY, 8, 8),
            (ForwardMode.TARGET_VERIFY, 5, 128),  # Per-token verify fallback.
            (ForwardMode.DRAFT_EXTEND_V2, 8, 8),
            (ForwardMode.DECODE, 1, 8),
        ):
            with (
                self.subTest(mode=mode, width=width, num_q_heads=num_q_heads),
                patch.object(
                    torch_mlu_ops,
                    "single_query_cached_kv_attn",
                    wraps=torch_mlu_ops.single_query_cached_kv_attn,
                ) as attention,
            ):
                self._check_attention(
                    mode, [width, width], None, context_len=32, num_q_heads=num_q_heads
                )
                for call in attention.call_args_list:
                    kwargs = call.kwargs
                    self.assertGreaterEqual(kwargs["block_tables"].shape[1] * 16, 35)
                    self.assertGreaterEqual(kwargs["max_context_len"], 35)

    def test_invalid_mixed_prefill_reqs_rejected(self):
        """Reject missing or out-of-range prefill request counts in mixed batches."""
        fixture = self._create_fixture(ForwardMode.MIXED, [2, 1], 1)
        for count in (None, -1, 3):
            with self.subTest(count=count):
                fixture.forward_batch.mixed_prefill_reqs = count
                with self.assertRaises(ValueError):
                    fixture.backend.init_forward_metadata(fixture.forward_batch)

    def test_unsupported_features_rejected(self):
        for mode, query_lens in (
            (ForwardMode.EXTEND, [2, 3]),
            (ForwardMode.DECODE, [1, 1]),
        ):
            fixture = self._create_fixture(mode, query_lens)
            cases = (
                ("logit_cap", 0.5),
                ("attn_type", AttentionType.ENCODER_ONLY),
                ("attn_type", AttentionType.DECODER_BIDIRECTIONAL),
                ("is_cross_attention", True),
                ("sinks", torch.zeros(8, device="mlu", dtype=fixture.q.dtype)),
            )
            for field, value in cases:
                with self.subTest(mode=mode, feature=field):
                    # Zero sinks still request unsupported semantics.
                    kwargs = {field: value} if field == "sinks" else {}
                    with (
                        patch.object(fixture.layer, field, value, create=True),
                        self.assertRaises(NotImplementedError),
                    ):
                        fixture.backend.forward(
                            fixture.q,
                            fixture.current_k,
                            fixture.current_v,
                            fixture.layer,
                            fixture.forward_batch,
                            save_kv_cache=True,
                            **kwargs,
                        )


if __name__ == "__main__":
    unittest.main()
