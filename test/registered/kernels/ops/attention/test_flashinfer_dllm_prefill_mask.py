import unittest
from math import log, sqrt
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.dllm.prefill_mask import build_dllm_prefill_blockwise_mask
from sglang.srt.layers.attention.flashinfer_backend import FlashInferAttnBackend
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

try:
    from flashinfer import (
        BatchPrefillWithPagedKVCacheWrapper,
        BatchPrefillWithRaggedKVCacheWrapper,
    )
    from flashinfer.cascade import merge_state

    _HAS_FLASHINFER = True
except ImportError:
    _HAS_FLASHINFER = False

# The blockwise-mask cases are pure CPU, but the FlashInfer parity cases they
# sit beside need a GPU, and a kernel test takes one suite. Running the cheap
# half on the GPU runner costs a few seconds; splitting the file to keep a CPU
# lane would cost a second fixture. 1-gpu-large is SM90, which is the shape the
# wrapper's backend pinning is about (see FlashInferAttnBackend.__init__).
register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-large")


def _dense_blockwise_reference(q, k, v, prefix_len, block_size):
    num_q_heads = q.shape[1]
    num_kv_heads = k.shape[1]
    if num_q_heads != num_kv_heads:
        assert num_q_heads % num_kv_heads == 0
        repeats = num_q_heads // num_kv_heads
        k = k.repeat_interleave(repeats, dim=1)
        v = v.repeat_interleave(repeats, dim=1)

    scores = torch.einsum("qhd,khd->hqk", q.float(), k.float()) / sqrt(q.shape[-1])
    query_positions = prefix_len + torch.arange(q.shape[0], device=q.device)
    key_positions = torch.arange(k.shape[0], device=q.device)
    query_blocks = torch.div(query_positions, block_size, rounding_mode="floor")
    key_blocks = torch.div(key_positions, block_size, rounding_mode="floor")
    mask = key_blocks[None, :] <= query_blocks[:, None]
    scores.masked_fill_(~mask[None, :, :], -torch.inf)
    probs = torch.softmax(scores, dim=-1)
    output = torch.einsum("hqk,khd->qhd", probs, v.float())
    # FlashInfer 0.6.x returns LSE in log2 scale.
    lse = torch.logsumexp(scores, dim=-1).transpose(0, 1).contiguous() / log(2.0)
    return output, lse


def _make_paged_cache(k, v, page_size):
    num_tokens, num_kv_heads, head_dim = k.shape
    num_pages = (num_tokens + page_size - 1) // page_size
    cache = torch.zeros(
        num_pages,
        2,
        page_size,
        num_kv_heads,
        head_dim,
        dtype=k.dtype,
        device=k.device,
    )
    for page_id in range(num_pages):
        start = page_id * page_size
        end = min(start + page_size, num_tokens)
        cache[page_id, 0, : end - start] = k[start:end]
        cache[page_id, 1, : end - start] = v[start:end]
    kv_indptr = torch.tensor([0, num_pages], dtype=torch.int32, device=k.device)
    kv_indices = torch.arange(num_pages, dtype=torch.int32, device=k.device)
    last_page_len = torch.tensor(
        [num_tokens - (num_pages - 1) * page_size],
        dtype=torch.int32,
        device=k.device,
    )
    return cache, kv_indptr, kv_indices, last_page_len


def _run_ragged_prefix_cascade(q, k_ext, v_ext, k_prefix, v_prefix, block_size):
    device = q.device
    extend_len = q.shape[0]
    num_q_heads = q.shape[1]
    num_kv_heads = k_ext.shape[1]
    head_dim = q.shape[-1]
    qo_indptr = torch.tensor([0, extend_len], dtype=torch.int32, device=device)
    mask = build_dllm_prefill_blockwise_mask(
        [k_prefix.shape[0]],
        [extend_len],
        block_size,
        device,
        include_prefix=False,
    )
    assert mask is not None

    workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=device)
    ragged = BatchPrefillWithRaggedKVCacheWrapper(workspace, "NHD", backend="fa2")
    ragged.begin_forward(
        qo_indptr,
        qo_indptr,
        num_q_heads,
        num_kv_heads,
        head_dim,
        q_data_type=q.dtype,
        custom_mask=mask,
    )
    current_out, current_lse = ragged.forward_return_lse(q, k_ext, v_ext, causal=False)

    page_size = 16
    cache, kv_indptr, kv_indices, last_page_len = _make_paged_cache(
        k_prefix, v_prefix, page_size
    )
    paged = BatchPrefillWithPagedKVCacheWrapper(workspace, "NHD", backend="fa2")
    paged.begin_forward(
        qo_indptr,
        kv_indptr,
        kv_indices,
        last_page_len,
        num_q_heads,
        num_kv_heads,
        head_dim,
        page_size,
        q_data_type=q.dtype,
    )
    prefix_out, prefix_lse = paged.forward_return_lse(q, cache, causal=False)
    return merge_state(current_out, current_lse, prefix_out, prefix_lse)


class TestDllmPrefillBlockwiseMask(CustomTestCase):
    def test_masked_and_unmasked_select_different_wrappers(self):
        unmasked_wrappers = [object()]
        masked_wrappers = [object()]
        backend = SimpleNamespace(
            prefill_wrappers_ragged=unmasked_wrappers,
            prefill_wrappers_ragged_custom_mask=masked_wrappers,
        )

        self.assertIs(
            FlashInferAttnBackend._select_prefill_ragged_wrappers(backend, None),
            unmasked_wrappers,
        )
        self.assertIs(
            FlashInferAttnBackend._select_prefill_ragged_wrappers(
                backend, torch.ones(1, dtype=torch.bool)
            ),
            masked_wrappers,
        )

        created = []

        def fake_wrapper(workspace, layout, backend):
            token = (workspace, layout, backend)
            created.append(token)
            return token

        multi_block = SimpleNamespace(
            block_size=32,
            prefill_block_size=128,
            requires_separate_context_encoding=False,
        )
        single_block = SimpleNamespace(
            block_size=32,
            prefill_block_size=32,
            requires_separate_context_encoding=False,
        )
        separate_context = SimpleNamespace(
            block_size=32,
            prefill_block_size=32,
            requires_separate_context_encoding=True,
        )
        module = "sglang.srt.layers.attention.flashinfer_backend"
        with patch(
            f"{module}.BatchPrefillWithRaggedKVCacheWrapper",
            side_effect=fake_wrapper,
            create=True,
        ):
            for cfg, skip_prefill in (
                (None, False),
                (single_block, False),
                (separate_context, False),
                (multi_block, True),
            ):
                stub = SimpleNamespace(
                    dllm_config=cfg, workspace_buffer="ws", num_wrappers=2
                )
                self.assertIsNone(
                    FlashInferAttnBackend._build_dllm_prefill_custom_mask_wrappers(
                        stub, skip_prefill
                    )
                )
            self.assertEqual(created, [])

            multi_stub = SimpleNamespace(
                dllm_config=multi_block, workspace_buffer="ws", num_wrappers=2
            )
            built = FlashInferAttnBackend._build_dllm_prefill_custom_mask_wrappers(
                multi_stub, False
            )
            self.assertEqual(len(built), 2)
            self.assertEqual(created, [("ws", "NHD", "fa2"), ("ws", "NHD", "fa2")])

    def test_ragged_multi_block_mask(self):
        mask = build_dllm_prefill_blockwise_mask(
            [0], [6], 2, torch.device("cpu"), include_prefix=False
        )
        expected = torch.tensor(
            [
                [1, 1, 0, 0, 0, 0],
                [1, 1, 0, 0, 0, 0],
                [1, 1, 1, 1, 0, 0],
                [1, 1, 1, 1, 0, 0],
                [1, 1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1, 1],
            ],
            dtype=torch.bool,
        )
        torch.testing.assert_close(mask.view(6, 6), expected)

    def test_paged_mask_includes_fully_visible_prefix(self):
        mask = build_dllm_prefill_blockwise_mask(
            [4], [4], 2, torch.device("cpu"), include_prefix=True
        )
        expected = torch.tensor(
            [
                [1, 1, 1, 1, 1, 1, 0, 0],
                [1, 1, 1, 1, 1, 1, 0, 0],
                [1, 1, 1, 1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1, 1, 1, 1],
            ],
            dtype=torch.bool,
        )
        torch.testing.assert_close(mask.view(4, 8), expected)

    def test_heterogeneous_batch_contains_all_request_segments(self):
        mask = build_dllm_prefill_blockwise_mask(
            [0, 4], [2, 4], 2, torch.device("cpu"), include_prefix=False
        )
        self.assertEqual(mask.numel(), 2 * 2 + 4 * 4)
        self.assertTrue(mask[:4].all())
        expected_second = torch.tensor(
            [
                [1, 1, 0, 0],
                [1, 1, 0, 0],
                [1, 1, 1, 1],
                [1, 1, 1, 1],
            ],
            dtype=torch.bool,
        )
        torch.testing.assert_close(mask[4:].view(4, 4), expected_second)

    def test_single_block_batch_needs_no_mask(self):
        mask = build_dllm_prefill_blockwise_mask(
            [0, 8], [2, 1], 2, torch.device("cpu"), include_prefix=False
        )
        self.assertIsNone(mask)

    def test_unaligned_prefix_crossing_block_needs_mask(self):
        mask = build_dllm_prefill_blockwise_mask(
            [1], [2], 2, torch.device("cpu"), include_prefix=False
        )
        expected = torch.tensor([[1, 0], [1, 1]], dtype=torch.bool)
        torch.testing.assert_close(mask.view(2, 2), expected)

    def test_invalid_lengths(self):
        with self.assertRaisesRegex(ValueError, "same length"):
            build_dllm_prefill_blockwise_mask(
                [0], [2, 4], 2, torch.device("cpu"), include_prefix=False
            )

    @unittest.skipUnless(
        _HAS_FLASHINFER and torch.cuda.is_available(),
        "FlashInfer and CUDA are required",
    )
    def test_flashinfer_ragged_output_matches_dense_reference(self):
        torch.manual_seed(0)
        device = torch.device("cuda")
        extend_len = 128
        block_size = 32
        num_q_heads = 16
        num_kv_heads = 4
        head_dim = 128
        dtype = torch.bfloat16

        mask = build_dllm_prefill_blockwise_mask(
            [0], [extend_len], block_size, device, include_prefix=False
        )
        qo_indptr = torch.tensor([0, extend_len], dtype=torch.int32, device=device)
        q = torch.randn(extend_len, num_q_heads, head_dim, dtype=dtype, device=device)
        k = torch.randn(extend_len, num_kv_heads, head_dim, dtype=dtype, device=device)
        v = torch.randn_like(k)

        workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=device)
        # Plan an unmasked auto wrapper first, matching server warmup order.
        # The masked path must use a separate FA2 wrapper and remain unaffected.
        unmasked_wrapper = BatchPrefillWithRaggedKVCacheWrapper(
            workspace, "NHD", backend="auto"
        )
        unmasked_indptr = torch.tensor([0, 2], dtype=torch.int32, device=device)
        unmasked_wrapper.begin_forward(
            unmasked_indptr,
            unmasked_indptr,
            num_q_heads,
            num_kv_heads,
            head_dim,
            q_data_type=q.dtype,
        )
        unmasked_wrapper.forward(q[:2], k[:2], v[:2], causal=False)

        wrapper = BatchPrefillWithRaggedKVCacheWrapper(workspace, "NHD", backend="fa2")
        wrapper.begin_forward(
            qo_indptr,
            qo_indptr,
            num_q_heads,
            num_kv_heads,
            head_dim,
            q_data_type=q.dtype,
            custom_mask=mask,
        )
        self.assertEqual(wrapper._backend, "fa2")
        actual = wrapper.forward(q, k, v, causal=False)

        expected, _ = _dense_blockwise_reference(
            q, k, v, prefix_len=0, block_size=block_size
        )
        torch.testing.assert_close(actual.float(), expected, rtol=2e-2, atol=2e-2)

        # Re-plan the unmasked wrapper after the masked run; its backend state
        # must remain independent from the dedicated masked wrapper.
        unmasked_wrapper.begin_forward(
            unmasked_indptr,
            unmasked_indptr,
            num_q_heads,
            num_kv_heads,
            head_dim,
            q_data_type=q.dtype,
        )
        unmasked_wrapper.forward(q[:2], k[:2], v[:2], causal=False)

    @unittest.skipUnless(
        _HAS_FLASHINFER and torch.cuda.is_available(),
        "FlashInfer and CUDA are required",
    )
    def test_prefix_cascade_matches_dense_reference(self):
        torch.manual_seed(1)
        device = torch.device("cuda")
        prefix_len, extend_len, block_size = 64, 128, 32
        num_heads, head_dim = 4, 64
        q = torch.randn(
            extend_len, num_heads, head_dim, dtype=torch.float16, device=device
        )
        k_ext = torch.randn_like(q)
        v_ext = torch.randn_like(q)
        k_prefix = torch.randn(
            prefix_len, num_heads, head_dim, dtype=q.dtype, device=device
        )
        v_prefix = torch.randn_like(k_prefix)

        actual, actual_lse = _run_ragged_prefix_cascade(
            q, k_ext, v_ext, k_prefix, v_prefix, block_size
        )
        expected, expected_lse = _dense_blockwise_reference(
            q,
            torch.cat([k_prefix, k_ext]),
            torch.cat([v_prefix, v_ext]),
            prefix_len,
            block_size,
        )
        torch.testing.assert_close(actual.float(), expected, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(
            actual_lse.float(), expected_lse, rtol=2e-2, atol=2e-2
        )

    @unittest.skipUnless(
        _HAS_FLASHINFER and torch.cuda.is_available(),
        "FlashInfer and CUDA are required",
    )
    def test_future_block_isolation(self):
        torch.manual_seed(2)
        device = torch.device("cuda")
        prefix_len, block_size, num_blocks = 64, 32, 4
        extend_len = block_size * num_blocks
        q = torch.randn(extend_len, 4, 64, dtype=torch.float16, device=device)
        k_ext = torch.randn_like(q)
        v_ext = torch.randn_like(q)
        k_prefix = torch.randn(prefix_len, 4, 64, dtype=q.dtype, device=device)
        v_prefix = torch.randn_like(k_prefix)

        before, _ = _run_ragged_prefix_cascade(
            q, k_ext, v_ext, k_prefix, v_prefix, block_size
        )
        last_block_start = extend_len - block_size
        k_mutated = k_ext.clone()
        v_mutated = v_ext.clone()
        k_mutated[last_block_start:] = torch.randn_like(k_mutated[last_block_start:])
        v_mutated[last_block_start:] = torch.randn_like(v_mutated[last_block_start:])
        after, _ = _run_ragged_prefix_cascade(
            q, k_mutated, v_mutated, k_prefix, v_prefix, block_size
        )

        torch.testing.assert_close(
            before[:last_block_start], after[:last_block_start], rtol=0, atol=0
        )
        self.assertGreater(
            (before[last_block_start:].float() - after[last_block_start:].float())
            .abs()
            .max()
            .item(),
            1e-3,
        )

    @unittest.skipUnless(
        _HAS_FLASHINFER and torch.cuda.is_available(),
        "FlashInfer and CUDA are required",
    )
    def test_paged_fallback_matches_dense_reference(self):
        torch.manual_seed(3)
        device = torch.device("cuda")
        prefix_len, extend_len, block_size = 64, 128, 32
        total_len, num_heads, head_dim = prefix_len + extend_len, 4, 64
        q = torch.randn(
            extend_len, num_heads, head_dim, dtype=torch.float16, device=device
        )
        k = torch.randn(total_len, num_heads, head_dim, dtype=q.dtype, device=device)
        v = torch.randn_like(k)
        mask = build_dllm_prefill_blockwise_mask(
            [prefix_len],
            [extend_len],
            block_size,
            device,
            include_prefix=True,
        )
        self.assertIsNotNone(mask)

        page_size = 16
        cache, kv_indptr, kv_indices, last_page_len = _make_paged_cache(k, v, page_size)
        workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=device)
        qo_indptr = torch.tensor([0, extend_len], dtype=torch.int32, device=device)
        wrapper = BatchPrefillWithPagedKVCacheWrapper(workspace, "NHD", backend="fa2")
        wrapper.begin_forward(
            qo_indptr,
            kv_indptr,
            kv_indices,
            last_page_len,
            num_heads,
            num_heads,
            head_dim,
            page_size,
            q_data_type=q.dtype,
            custom_mask=mask,
        )
        actual = wrapper.forward(q, cache, causal=False)
        expected, _ = _dense_blockwise_reference(
            q, k, v, prefix_len=prefix_len, block_size=block_size
        )
        torch.testing.assert_close(actual.float(), expected, rtol=2e-2, atol=2e-2)


if __name__ == "__main__":
    unittest.main()
