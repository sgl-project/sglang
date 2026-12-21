import unittest
from dataclasses import replace

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.utils import is_flashinfer_available
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kits.attention_unittest import case_checks, dense_cases
from sglang.test.kits.attention_unittest.attention_methods.dense_attention import (
    DenseAttentionCase,
    build_dense_attention_fixture,
    make_swa_no_prefix_input_config_cases,
    make_swa_prefix_input_config_cases,
    run_dense_attention_case,
)
from sglang.test.kits.attention_unittest.runner_modes.cuda_graph_decode_runner import (
    run_dense_cuda_graph_decode_case,
)
from sglang.test.kits.attention_unittest.runner_modes.speculative_target_verify_runner import (
    _prepare_spec_verify_batch,
    run_dense_spec_verify_case,
    run_dense_spec_verify_cuda_graph_case,
)
from sglang.test.kits.attention_unittest.runner_modes.split_op_runner import (
    run_dense_split_op_extend_case,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=29, stage="base-b", runner_config="4-gpu-b200")
register_cuda_ci(est_time=26, stage="base-b", runner_config="1-gpu-large")


@unittest.skipIf(
    not torch.cuda.is_available() or not is_flashinfer_available(),
    "CUDA + flashinfer are required",
)
class TestFlashInferSWAAttentionBackendCorrectness(CustomTestCase):
    # FlashInfer SM90 prefill kernels require value head dim in {64, 128, 256}.
    HEAD_DIM = 64
    HIDDEN_SIZE = 256

    CASES = make_swa_no_prefix_input_config_cases(
        "flashinfer"
    ) + make_swa_prefix_input_config_cases("flashinfer")
    # Paged-only prefill has no ragged pass / custom prefix mask, so the kernel
    # must enforce the window; the long case puts tokens past the window.
    PAGED_MODE_CASES = CASES + (
        DenseAttentionCase(
            name="swa_extend_no_prefix_above_window_long",
            backend="flashinfer",
            forward_mode=ForwardMode.EXTEND,
            num_heads=4,
            num_kv_heads=4,
            page_size=16,
            prefix_lens=(0, 0, 0),
            extend_lens=(6, 8, 12),
            sliding_window_size=4,
        ),
    )
    # Above-window decode case requires the `extend_window` reference rule
    # (window+1 keys), not the `min_seq_len_window` rule — FlashInfer's
    # decode metadata uses `clamp(seq_lens, max=window+1)` per
    # `flashinfer_backend.py:1031`. See `_SWA_DECODE_EXTEND_WINDOW` in
    # `common/attention_methods/dense_attention.py`.
    CUDA_GRAPH_CASES = dense_cases.swa_decode_cases("flashinfer")
    # NOTE: a `runner_split_op_swa_extend_prefix_within_window` clone of the
    # triton SWA test fails on flashinfer (~0.21 max diff). FlashInfer's
    # prefill-split path does not handle SWA prefix the same way as triton;
    # the projected EXTEND covers the prefix path through the unsplit kernel
    # which does match the reference. Investigate before adding split_op
    # prefix to flashinfer SWA.
    SPLIT_OP_CASES = dense_cases.swa_split_op_cases("flashinfer", with_prefix=False)
    SPEC_VERIFY_CASES = (
        dense_cases.swa_verify("flashinfer", "dflash"),
        # One request below the window, one at it, and one above.
        dense_cases.swa_verify(
            "flashinfer", "dflash", shape="window_edges", prefix_lens=(1, 4, 9)
        ),
    )
    SPEC_VERIFY_CUDA_GRAPH_CASES = (
        dense_cases.swa_verify("flashinfer", "dflash", cuda_graph=True),
    )

    def test_projected_swa_attention_cases(self):
        case_checks.run_cases(
            self,
            self.CASES,
            run_dense_attention_case,
            head_dim=self.HEAD_DIM,
            hidden_size=self.HIDDEN_SIZE,
        )

    def test_projected_swa_attention_cases_paged_mode(self):
        for case in self.PAGED_MODE_CASES:
            with self.subTest(case=case.name, backend=case.backend, mode="paged"):
                with envs.SGLANG_FLASHINFER_USE_PAGED.override(True):
                    run_dense_attention_case(
                        self,
                        case,
                        head_dim=self.HEAD_DIM,
                        hidden_size=self.HIDDEN_SIZE,
                    )

    def test_full_layer_ragged_prefill_reads_cached_prefix_only(self):
        """Full attention must ignore stale K/V in unwritten extend slots."""
        case = DenseAttentionCase(
            name="swa_full_layer_ragged_prefix_only",
            backend="flashinfer",
            forward_mode=ForwardMode.EXTEND,
            num_heads=4,
            num_kv_heads=4,
            page_size=16,
            prefix_lens=(7,),
            extend_lens=(7,),
            sliding_window_size=4,
        )
        with envs.SGLANG_FLASHINFER_USE_PAGED.override(False):
            fixture = build_dense_attention_fixture(
                self, case, head_dim=128, max_context_len=32, dtype=torch.bfloat16
            )
        self.addCleanup(fixture.runner._server_args_override.restore)
        full = RadixAttention(
            num_heads=4,
            head_dim=128,
            scaling=fixture.actual_module.attn.scaling,
            num_kv_heads=4,
            layer_id=0,
            sliding_window_size=-1,
        )
        q = torch.zeros(7, 4, 128, dtype=torch.bfloat16, device="cuda")
        k = torch.zeros(14, 4, 128, dtype=torch.bfloat16, device="cuda")
        v = torch.zeros_like(k)
        q[:, :, 0] = 16
        k[0, :, 0] = 16
        v[0] = 8
        pool = fixture.runner.token_to_kv_pool
        prefix_locs = fixture.runner.req_to_token_pool.req_to_token[0, :7].long()
        pool.set_kv_buffer(full, prefix_locs, k[:7], v[:7])
        batch = fixture.forward_batch
        poison_k = torch.zeros_like(k[7:])
        poison_k[:, :, 0] = 16
        pool.set_kv_buffer(
            full, batch.out_cache_loc, poison_k, torch.full_like(v[7:], -8)
        )
        with (
            torch.no_grad(),
            forward_context(ForwardContext(attn_backend=fixture.backend)),
        ):
            fixture.backend.init_forward_metadata(batch)
            actual = full(q, k[7:], v[7:], batch, save_kv_cache=False).view(7, 4, 128)
        torch.testing.assert_close(
            actual, actual.new_full((7, 4, 128), 8), atol=0.04, rtol=0
        )

    # Layout-robustness. See dense/test_triton.py for the full rationale.
    # The default `shuffled_pages` is already exercised by
    # test_projected_swa_attention_cases on the existing case list.
    # This method opts into the more aggressive interleaved_pages +
    # non_monotonic_extend on within-window extend + decode.
    LAYOUT_ROBUSTNESS_CASES = (
        DenseAttentionCase(
            name="layout_swa_extend_below_window",
            backend="flashinfer",
            forward_mode=ForwardMode.EXTEND,
            num_heads=8,
            num_kv_heads=4,
            page_size=16,
            prefix_lens=(0,),
            extend_lens=(10,),
            sliding_window_size=12,
        ),
        DenseAttentionCase(
            name="layout_swa_decode_within_window",
            backend="flashinfer",
            forward_mode=ForwardMode.DECODE,
            num_heads=8,
            num_kv_heads=4,
            page_size=16,
            prefix_lens=(8, 10),
            sliding_window_size=12,
        ),
    )

    def test_layout_robustness_cases(self):
        case_checks.check_layouts(
            self,
            self.LAYOUT_ROBUSTNESS_CASES,
            run_dense_attention_case,
            head_dim=self.HEAD_DIM,
            hidden_size=self.HIDDEN_SIZE,
        )

    def test_runner_mode_cuda_graph_decode_cases(self):
        case_checks.run_cases(
            self,
            self.CUDA_GRAPH_CASES,
            run_dense_cuda_graph_decode_case,
            head_dim=self.HEAD_DIM,
            hidden_size=self.HIDDEN_SIZE,
        )

    def test_runner_mode_split_op_extend_cases(self):
        case_checks.check_split_op(
            self,
            self.SPLIT_OP_CASES,
            run_dense_split_op_extend_case,
            head_dim=self.HEAD_DIM,
            hidden_size=self.HIDDEN_SIZE,
        )

    def test_runner_mode_spec_verify_cases(self):
        case_checks.check_spec_verify(
            self,
            self.SPEC_VERIFY_CASES,
            run_dense_spec_verify_case,
            head_dim=self.HEAD_DIM,
            hidden_size=self.HIDDEN_SIZE,
        )

    def test_runner_mode_spec_verify_cuda_graph_cases(self):
        case_checks.check_spec_verify(
            self,
            self.SPEC_VERIFY_CUDA_GRAPH_CASES,
            run_dense_spec_verify_cuda_graph_case,
            head_dim=self.HEAD_DIM,
            hidden_size=self.HIDDEN_SIZE,
        )

    def test_cuda_graph_verify_keeps_swa_and_full_masks_separate(self):
        """Full-attention verify planning must not overwrite SWA custom_mask_buf."""
        case = DenseAttentionCase(
            name="ngram_verify_swa_and_full",
            backend="flashinfer",
            forward_mode=ForwardMode.TARGET_VERIFY,
            num_heads=4,
            num_kv_heads=4,
            page_size=16,
            prefix_lens=(8,),
            extend_lens=(3,),
            sliding_window_size=4,
        )
        fixture = build_dense_attention_fixture(
            self, case, head_dim=self.HEAD_DIM, disable_cuda_graph=False
        )
        self.addCleanup(fixture.runner._server_args_override.restore)
        backend = fixture.backend
        batch = fixture.forward_batch
        swa = fixture.actual_module.attn
        full = RadixAttention(
            num_heads=case.num_heads,
            head_dim=self.HEAD_DIM,
            scaling=swa.scaling,
            num_kv_heads=case.num_kv_heads,
            layer_id=swa.layer_id,
            sliding_window_size=-1,
        )

        (seq_len,) = case.seq_lens
        k = torch.zeros(
            seq_len,
            case.num_kv_heads,
            self.HEAD_DIM,
            device="cuda",
            dtype=torch.float16,
        )
        v = torch.zeros_like(k)
        # Positions [0, 4) are outside all SWA windows; positions [4, 6) leave
        # the window as queries advance from position 8 -> 9 -> 10.
        v[0:4] = 10.0
        v[4:6] = 20.0
        q = torch.zeros_like(k[: case.num_input_tokens])
        locs = fixture.runner.req_to_token_pool.req_to_token[0, :seq_len].long()
        fixture.runner.token_to_kv_pool.set_kv_buffer(swa, locs, k, v)

        def run_attention():
            return (
                swa(q, None, None, batch, save_kv_cache=False),
                full(q, None, None, batch, save_kv_cache=False),
            )

        # Compute eager reference before CUDA graph capture.
        with (
            torch.no_grad(),
            forward_context(ForwardContext(attn_backend=backend)),
        ):
            _prepare_spec_verify_batch(
                case, batch, topk=1, spec_kind="ngram", device="cuda"
            )
            backend.init_forward_metadata(batch)
            eager_swa, eager_full = run_attention()

        capture_case = replace(case, prefix_lens=(1,))
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with (
            torch.no_grad(),
            torch.cuda.stream(stream),
            forward_context(ForwardContext(attn_backend=backend)),
        ):
            backend.init_cuda_graph_state(case.batch_size, case.num_input_tokens)
            self.assertEqual(len(backend.cuda_graph_custom_mask), 0)

            _prepare_spec_verify_batch(
                capture_case, batch, topk=1, spec_kind="ngram", device="cuda"
            )
            backend.init_forward_metadata_out_graph(batch, in_capture=True)
            mask_ptrs = [mask.data_ptr() for mask in backend.cuda_graph_custom_mask]
            self.assertEqual(len(mask_ptrs), backend.num_wrappers)
            self.assertEqual(len(set(mask_ptrs)), backend.num_wrappers)
            for idx, wrapper in enumerate(
                backend.prefill_cuda_graph_metadata[case.batch_size]
            ):
                self.assertIs(
                    wrapper._custom_mask_buf, backend.cuda_graph_custom_mask[idx]
                )
                self.assertEqual(wrapper._custom_mask_buf.data_ptr() % 4, 0)

            run_attention()
            with torch.cuda.graph(graph, stream=stream):
                swa_output, full_output = run_attention()

            _prepare_spec_verify_batch(
                case, batch, topk=1, spec_kind="ngram", device="cuda"
            )
            backend.init_forward_metadata_out_graph(batch)
            self.assertEqual(
                [mask.data_ptr() for mask in backend.cuda_graph_custom_mask], mask_ptrs
            )
            graph.replay()
        torch.cuda.current_stream().wait_stream(stream)

        # With zero Q/K, each output row is the uniform mean of its visible V rows.
        # Full attention sees 9, 10, 11 keys with total sum 4*10 + 2*20 = 80.
        # SWA (window=4) sees 5 keys/query: [4..8]->8, [5..9]->4, [6..10]->0.
        expected_full = (80.0 / q.new_tensor([9, 10, 11]))[:, None].expand_as(
            full_output
        )
        expected_swa = q.new_tensor([8.0, 4.0, 0.0])[:, None].expand_as(swa_output)
        torch.testing.assert_close(full_output, expected_full, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(swa_output, expected_swa, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(full_output, eager_full, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(swa_output, eager_swa, atol=1e-2, rtol=1e-2)

    def test_cuda_graph_verify_without_custom_mask_skips_alloc(self):
        """Mask-free verify (linear DFlash) must allocate zero custom_mask bytes."""
        case, topk, spec_kind = self.SPEC_VERIFY_CUDA_GRAPH_CASES[0]
        fixture = build_dense_attention_fixture(
            self, case, head_dim=self.HEAD_DIM, disable_cuda_graph=False
        )
        self.addCleanup(fixture.runner._server_args_override.restore)
        backend = fixture.backend
        batch = fixture.forward_batch

        backend.init_cuda_graph_state(case.batch_size, case.num_input_tokens)
        self.assertEqual(backend.cuda_graph_custom_mask, [])

        _prepare_spec_verify_batch(
            case, batch, topk=topk, spec_kind=spec_kind, device="cuda"
        )
        with forward_context(ForwardContext(attn_backend=backend)):
            backend.init_forward_metadata_out_graph(batch, in_capture=True)

        self.assertEqual(backend.cuda_graph_custom_mask, [])
        for wrapper in backend.prefill_cuda_graph_metadata[case.batch_size]:
            self.assertIsNone(wrapper._custom_mask_buf)

    def test_cuda_graph_reinit_releases_forward_metadata(self):
        """Re-calling init_cuda_graph_state() must release forward_metadata and masks."""
        case = DenseAttentionCase(
            name="ngram_verify_reinit_cleanup",
            backend="flashinfer",
            forward_mode=ForwardMode.TARGET_VERIFY,
            num_heads=4,
            num_kv_heads=4,
            page_size=16,
            prefix_lens=(8,),
            extend_lens=(3,),
            sliding_window_size=4,
        )
        fixture = build_dense_attention_fixture(
            self, case, head_dim=self.HEAD_DIM, disable_cuda_graph=False
        )
        self.addCleanup(fixture.runner._server_args_override.restore)
        backend = fixture.backend
        batch = fixture.forward_batch

        backend.init_cuda_graph_state(case.batch_size, case.num_input_tokens)
        _prepare_spec_verify_batch(
            case, batch, topk=1, spec_kind="ngram", device="cuda"
        )
        with forward_context(ForwardContext(attn_backend=backend)):
            backend.init_forward_metadata_out_graph(batch, in_capture=True)

        self.assertIsNotNone(backend.forward_metadata)
        self.assertEqual(len(backend.cuda_graph_custom_mask), backend.num_wrappers)

        backend.init_cuda_graph_state(case.batch_size, case.num_input_tokens)
        self.assertIsNone(backend.forward_metadata)
        self.assertEqual(backend.cuda_graph_custom_mask, [])
        self.assertEqual(backend.prefill_cuda_graph_metadata, {})
        self.assertEqual(backend.decode_cuda_graph_metadata, {})


if __name__ == "__main__":
    unittest.main()
