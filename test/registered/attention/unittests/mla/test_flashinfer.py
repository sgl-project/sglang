import copy
import unittest

import torch

from sglang.test.kits.attention_unittest import case_checks, mla_cases
from sglang.test.kits.attention_unittest.attention_methods.mla_attention import (
    build_mla_attention_fixture,
    make_mla_cases,
    run_mla_attention_case,
)
from sglang.test.kits.attention_unittest.runner_modes.cuda_graph_decode_runner import (
    run_mla_cuda_graph_decode_case,
)
from sglang.test.kits.attention_unittest.runner_modes.speculative_draft_runner import (
    run_mla_eagle_draft_cuda_graph_runner_case,
)
from sglang.test.kits.attention_unittest.runner_modes.speculative_target_verify_runner import (
    _prepare_spec_verify_batch,
    run_mla_eagle_verify_case,
    run_mla_eagle_verify_cuda_graph_case,
)
from sglang.test.kits.attention_unittest.runner_modes.split_op_runner import (
    run_mla_split_op_extend_case,
)
from sglang.test.test_utils import CustomTestCase

MLA_SHAPE_KWARGS = dict(
    kv_lora_rank=512,
    qk_rope_head_dim=64,
    hidden_size=1024,
)


from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=28, stage="base-b", runner_config="4-gpu-b200")
register_cuda_ci(est_time=21, stage="base-b", runner_config="1-gpu-large")


@unittest.skipIf(not torch.cuda.is_available(), "CUDA is required")
class TestFlashInferMLAAttentionBackendCorrectness(CustomTestCase):
    CASES = make_mla_cases("flashinfer")
    CUDA_GRAPH_CASES = (
        mla_cases.decode(
            "flashinfer",
            "runner_cuda_graph_decode_page_boundary",
            prefix_lens=(14, 15, 16),
        ),
    )
    SPLIT_OP_CASES = (
        (
            mla_cases.extend(
                "flashinfer",
                "runner_split_op_mla_extend_ragged_page_boundary",
                prefix_lens=(0, 8, 16),
                extend_lens=(15, 8, 1),
            ),
            32,
        ),
    )
    EAGLE_VERIFY_CASES = (
        (mla_cases.verify("flashinfer", "runner_eagle_verify_mla_chain"), 1),
    )
    EAGLE_VERIFY_CUDA_GRAPH_CASES = (
        (mla_cases.verify("flashinfer", "runner_cuda_graph_eagle_verify_mla_chain"), 1),
    )
    EAGLE_DRAFT_RUNNER_CASES = (
        (
            mla_cases.decode(
                "flashinfer",
                "runner_eagle_draft_decode_mla_cuda_graph_chain",
                prefix_lens=(4, 7),
            ),
            1,
            3,
        ),
    )

    def test_tiny_deepseek_mla_attention_cases(self):
        case_checks.run_cases(
            self, self.CASES, run_mla_attention_case, **MLA_SHAPE_KWARGS
        )

    # Layout-robustness. See dense/test_triton.py for the full
    # rationale. FlashInfer MLA crashes with
    # `AcceleratorError: an illegal memory access was encountered`
    # on both EXTEND under interleaved_pages and non_monotonic_extend,
    # and crashes with `CUBLAS_STATUS_EXECUTION_FAILED` on DECODE under
    # interleaved_pages. The crashes happen inside FlashInfer's MLA
    # paged-prefill / paged-decode metadata; the kernel assumes a
    # tidy page-table layout that the non-tidy variants violate.
    # Documented as LAYOUT_KNOWN_FAILURES so the test method records
    # the production-side cause for future readers.
    LAYOUT_ROBUSTNESS_CASES = mla_cases.layout_cases("flashinfer")
    LAYOUT_KNOWN_FAILURES = {
        ("layout_mla_extend_prefix_exact_page", "interleaved_pages"): (
            "FlashInfer MLA paged-prefill metadata assumes a tidy "
            "page-table layout; interleaved pages trip an illegal "
            "memory access inside the kernel."
        ),
        ("layout_mla_extend_prefix_exact_page", "non_monotonic_extend"): (
            "FlashInfer MLA paged-prefill metadata assumes monotonic "
            "out_cache_loc within an extend; scattered extend slots "
            "trip an illegal memory access."
        ),
        ("layout_mla_decode_page_boundary", "interleaved_pages"): (
            "FlashInfer MLA paged-decode metadata raises "
            "CUBLAS_STATUS_EXECUTION_FAILED on interleaved-page layouts."
        ),
    }

    def test_layout_robustness_cases(self):
        case_checks.check_layouts(
            self,
            self.LAYOUT_ROBUSTNESS_CASES,
            run_mla_attention_case,
            known_failures=self.LAYOUT_KNOWN_FAILURES,
            **MLA_SHAPE_KWARGS,
        )

    def test_runner_mode_cuda_graph_decode_cases(self):
        case_checks.run_cases(
            self,
            self.CUDA_GRAPH_CASES,
            run_mla_cuda_graph_decode_case,
            **MLA_SHAPE_KWARGS,
        )

    def test_runner_mode_split_op_extend_cases(self):
        case_checks.check_split_op(
            self, self.SPLIT_OP_CASES, run_mla_split_op_extend_case, **MLA_SHAPE_KWARGS
        )

    def test_runner_mode_eagle_verify_cases(self):
        for case, topk in self.EAGLE_VERIFY_CASES:
            with self.subTest(case=case.name, backend=case.backend, topk=topk):
                run_mla_eagle_verify_case(
                    self,
                    case,
                    topk=topk,
                    **MLA_SHAPE_KWARGS,
                )

    def test_runner_mode_eagle_verify_cuda_graph_cases(self):
        for case, topk in self.EAGLE_VERIFY_CUDA_GRAPH_CASES:
            with self.subTest(case=case.name, backend=case.backend, topk=topk):
                run_mla_eagle_verify_cuda_graph_case(
                    self,
                    case,
                    topk=topk,
                    **MLA_SHAPE_KWARGS,
                )

    def test_overlapping_verify_metadata(self):
        """A queued verify step must see its own lengths and offsets."""
        case, topk = self.EAGLE_VERIFY_CUDA_GRAPH_CASES[0]
        fixture = build_mla_attention_fixture(
            self,
            case,
            disable_cuda_graph=False,
            runner_batch_size=case.batch_size,
            **MLA_SHAPE_KWARGS,
        )
        backend = fixture.backend
        batch = fixture.forward_batch
        _prepare_spec_verify_batch(
            case, batch, topk=topk, device="cuda", spec_kind="eagle"
        )
        other = copy.copy(batch)
        other.seq_lens = batch.seq_lens - 1
        other.seq_lens_cpu = batch.seq_lens_cpu - 1
        other.seq_lens_sum = batch.seq_lens_sum - case.batch_size
        backend.init_cuda_graph_state(
            max_bs=case.batch_size, max_num_tokens=case.num_input_tokens
        )
        backend.init_forward_metadata_out_graph(batch, in_capture=True)
        backend.init_forward_metadata_out_graph(batch)
        torch.cuda.synchronize()

        # Keep both plans queued behind work on the same stream.
        torch.cuda._sleep(40_000_000)
        backend.init_forward_metadata_out_graph(batch)
        wrapper = backend.prefill_cuda_graph_metadata[case.batch_size]
        lengths = wrapper._kv_len_arr_buf.clone()
        offsets = wrapper._kv_indptr_buf.clone()
        backend.init_forward_metadata_out_graph(other)

        expected = batch.seq_lens_cpu + batch.spec_info.draft_token_num
        torch.testing.assert_close(lengths.cpu(), expected)
        torch.testing.assert_close(
            offsets[1:].cpu(), expected.cumsum(0, dtype=torch.int32)
        )
        torch.testing.assert_close(wrapper._kv_len_arr_buf.cpu(), expected - 1)

    def test_runner_mode_eagle_draft_cuda_graph_runner_cases(self):
        # Backend gate (KNOWN_FAILURES.md §3): FlashInfer MLA multi-step
        # draft CG capture/replay produces numerically wrong outputs on
        # Blackwell (SM10.x) — observed max abs diff ~22 vs reference on
        # GB300. Cause: the FlashInfer MLA decode kernel in the container
        # targets SM9x and falls back to a generic path on SM10.x that
        # does not restore metadata buffers correctly under graph replay.
        # The eager and DRAFT_EXTEND paths are unaffected; only this CG
        # decode runner regresses. Skip on SM10.x until FlashInfer ships
        # an SM10.x-compiled MLA multi-step decode kernel.
        major, minor = torch.cuda.get_device_capability()
        if major >= 10:
            self.skipTest(
                f"FlashInfer MLA EAGLE draft CG produces wrong outputs on "
                f"SM{major}.{minor} — FlashInfer MLA decode kernel falls back "
                f"to a generic path that breaks under graph replay. See "
                f"KNOWN_FAILURES.md §3. Update FlashInfer to a version that "
                f"ships an SM{major}.x-compiled MLA multi-step decode kernel."
            )
        case_checks.check_eagle_draft(
            self,
            self.EAGLE_DRAFT_RUNNER_CASES,
            run_mla_eagle_draft_cuda_graph_runner_case,
            **MLA_SHAPE_KWARGS,
        )


if __name__ == "__main__":
    unittest.main()
