import unittest
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention import flashinfer_backend as fb
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.utils import is_flashinfer_available
from sglang.test.ci.ci_register import register_cuda_ci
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
    CUDA_GRAPH_CASES = (
        DenseAttentionCase(
            name="runner_cuda_graph_swa_decode_within_window",
            backend="flashinfer",
            forward_mode=ForwardMode.DECODE,
            num_heads=4,
            num_kv_heads=4,
            page_size=16,
            prefix_lens=(1, 2, 3),
            sliding_window_size=4,
        ),
        DenseAttentionCase(
            name="runner_cuda_graph_swa_decode_above_window",
            backend="flashinfer",
            forward_mode=ForwardMode.DECODE,
            num_heads=4,
            num_kv_heads=4,
            page_size=16,
            prefix_lens=(7, 8, 9),
            sliding_window_size=4,
        ),
    )
    # NOTE: a `runner_split_op_swa_extend_prefix_within_window` clone of the
    # triton SWA test fails on flashinfer (~0.21 max diff). FlashInfer's
    # prefill-split path does not handle SWA prefix the same way as triton;
    # the projected EXTEND covers the prefix path through the unsplit kernel
    # which does match the reference. Investigate before adding split_op
    # prefix to flashinfer SWA.
    SPLIT_OP_CASES = (
        (
            DenseAttentionCase(
                name="runner_split_op_swa_extend_no_prefix_window_edges",
                backend="flashinfer",
                forward_mode=ForwardMode.EXTEND,
                num_heads=4,
                num_kv_heads=4,
                page_size=16,
                prefix_lens=(0, 0, 0),
                extend_lens=(3, 4, 5),
                sliding_window_size=4,
            ),
            16,
        ),
    )
    SPEC_VERIFY_CASES = (
        (
            DenseAttentionCase(
                name="runner_dflash_verify_swa_chain",
                backend="flashinfer",
                forward_mode=ForwardMode.TARGET_VERIFY,
                num_heads=4,
                num_kv_heads=4,
                page_size=16,
                prefix_lens=(3, 5),
                extend_lens=(3, 3),
                sliding_window_size=4,
            ),
            1,
            "dflash",
        ),
        (
            DenseAttentionCase(
                name="runner_dflash_verify_swa_window_edges",
                backend="flashinfer",
                forward_mode=ForwardMode.TARGET_VERIFY,
                num_heads=4,
                num_kv_heads=4,
                page_size=16,
                # Straddle the window: one request below, one at, one above.
                prefix_lens=(1, 4, 9),
                extend_lens=(3, 3, 3),
                sliding_window_size=4,
            ),
            1,
            "dflash",
        ),
    )
    SPEC_VERIFY_CUDA_GRAPH_CASES = (
        (
            DenseAttentionCase(
                name="runner_cuda_graph_dflash_verify_swa_chain",
                backend="flashinfer",
                forward_mode=ForwardMode.TARGET_VERIFY,
                num_heads=4,
                num_kv_heads=4,
                page_size=16,
                prefix_lens=(3, 5),
                extend_lens=(3, 3),
                sliding_window_size=4,
            ),
            1,
            "dflash",
        ),
    )

    def test_projected_swa_attention_cases(self):
        for case in self.CASES:
            with self.subTest(case=case.name, backend=case.backend):
                run_dense_attention_case(
                    self,
                    case,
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
        for case in self.LAYOUT_ROBUSTNESS_CASES:
            for layout in ("interleaved_pages", "non_monotonic_extend"):
                if layout == "non_monotonic_extend" and case.forward_mode.is_decode():
                    continue
                with self.subTest(case=case.name, layout=layout):
                    run_dense_attention_case(
                        self,
                        case,
                        head_dim=self.HEAD_DIM,
                        hidden_size=self.HIDDEN_SIZE,
                        loc_layout=layout,
                    )

    def test_runner_mode_cuda_graph_decode_cases(self):
        for case in self.CUDA_GRAPH_CASES:
            with self.subTest(case=case.name, backend=case.backend):
                run_dense_cuda_graph_decode_case(
                    self,
                    case,
                    head_dim=self.HEAD_DIM,
                    hidden_size=self.HIDDEN_SIZE,
                )

    def test_runner_mode_split_op_extend_cases(self):
        for case, static_num_tokens in self.SPLIT_OP_CASES:
            for breakable in (False, True):
                runner = "bcg" if breakable else "pcg"
                with self.subTest(
                    case=case.name,
                    backend=case.backend,
                    runner=runner,
                ):
                    run_dense_split_op_extend_case(
                        self,
                        case,
                        breakable=breakable,
                        static_num_tokens=static_num_tokens,
                        head_dim=self.HEAD_DIM,
                        hidden_size=self.HIDDEN_SIZE,
                    )

    def test_runner_mode_spec_verify_cases(self):
        for case, topk, spec_kind in self.SPEC_VERIFY_CASES:
            with self.subTest(
                case=case.name,
                backend=case.backend,
                topk=topk,
                spec_kind=spec_kind,
            ):
                run_dense_spec_verify_case(
                    self,
                    case,
                    topk=topk,
                    spec_kind=spec_kind,
                    head_dim=self.HEAD_DIM,
                    hidden_size=self.HIDDEN_SIZE,
                )

    def test_runner_mode_spec_verify_cuda_graph_cases(self):
        for case, topk, spec_kind in self.SPEC_VERIFY_CUDA_GRAPH_CASES:
            if spec_kind != "dflash":
                with self.subTest(
                    case=case.name,
                    backend=case.backend,
                    topk=topk,
                    spec_kind=spec_kind,
                ):
                    run_dense_spec_verify_cuda_graph_case(
                        self,
                        case,
                        topk=topk,
                        spec_kind=spec_kind,
                        head_dim=self.HEAD_DIM,
                        hidden_size=self.HIDDEN_SIZE,
                    )
                continue

            for pad_style in ("small_real", "prod_fill"):
                with self.subTest(
                    case=case.name,
                    backend=case.backend,
                    topk=topk,
                    spec_kind=spec_kind,
                    pad_style=pad_style,
                ):
                    orig_fast = fb.fast_prefill_plan
                    recorded = []

                    def spy_fast_prefill_plan(
                        wrapper, qo_indptr, paged_kv_indptr, *args, **kwargs
                    ):
                        recorded.append(
                            (
                                qo_indptr.detach().cpu().clone(),
                                paged_kv_indptr.detach().cpu().clone(),
                                kwargs["qo_indptr_host"].clone(),
                                kwargs["kv_indptr_host"].clone(),
                                kwargs["kv_lens_host"].clone(),
                            )
                        )
                        return orig_fast(
                            wrapper, qo_indptr, paged_kv_indptr, *args, **kwargs
                        )

                    with patch.object(fb, "fast_prefill_plan", spy_fast_prefill_plan):
                        run_dense_spec_verify_cuda_graph_case(
                            self,
                            case,
                            topk=topk,
                            spec_kind=spec_kind,
                            head_dim=self.HEAD_DIM,
                            hidden_size=self.HIDDEN_SIZE,
                            pad_style=pad_style,
                        )

                    self.assertGreater(
                        len(recorded),
                        0,
                        "SWA DFLASH_VERIFY CUDA graph replay must run fast_prefill_plan",
                    )
                    for qo_dev, kv_dev, qo_host, kv_host, kv_lens_host in recorded:
                        self.assertTrue(
                            torch.equal(qo_host, qo_dev),
                            f"qo_indptr mismatch: host={qo_host.tolist()} vs device={qo_dev.tolist()}",
                        )
                        self.assertTrue(
                            torch.equal(kv_host, kv_dev),
                            f"kv_indptr mismatch: host={kv_host.tolist()} vs device={kv_dev.tolist()}",
                        )
                        self.assertTrue(
                            torch.equal(kv_lens_host, kv_dev.diff()),
                            f"kv_lens mismatch: host={kv_lens_host.tolist()} vs device={kv_dev.diff().tolist()}",
                        )


if __name__ == "__main__":
    unittest.main()
