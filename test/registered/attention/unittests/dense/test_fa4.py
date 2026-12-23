import unittest

import torch

from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.utils import is_sm100_or_sm110_supported
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kits.attention_unittest import dense_cases
from sglang.test.kits.attention_unittest.attention_methods.dense_attention import (
    DENSE_ATOL,
    DENSE_RTOL,
    DenseAttentionCase,
    build_dense_attention_fixture,
    dense_attention_reference_with_custom_mask,
    expected_dense_fixture_output,
    make_dense_cases,
    run_dense_attention_case,
)
from sglang.test.kits.attention_unittest.flash_attention import FlashAttentionMixin
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=53, stage="base-b", runner_config="4-gpu-b200")
register_cuda_ci(est_time=39, stage="base-b", runner_config="1-gpu-large")


@unittest.skipIf(not torch.cuda.is_available(), "CUDA is required")
class TestFA4DenseAttentionBackendCorrectness(FlashAttentionMixin, CustomTestCase):
    # FlashAttention kernels are most stable in this harness with FA-friendly dims.
    HEAD_DIM = 64
    HIDDEN_SIZE = 256

    CASES = make_dense_cases("fa4")
    CUDA_GRAPH_CASES = (
        dense_cases.decode(
            "fa4",
            "runner_cuda_graph_fa4_mha_decode_page_boundary",
            prefix_lens=(14, 15, 16),
        ),
    )
    DRAFT_EXTEND_V2_CUDA_GRAPH_CASES = (
        dense_cases.draft_extend(
            "fa4", "runner_cuda_graph_fa4_eagle_draft_extend_v2_fixed_tokens"
        ),
    )
    SPEC_VERIFY_CHAIN_CASES = dense_cases.fa_verify_chain_cases("fa4")
    SPEC_VERIFY_CHAIN_CUDA_GRAPH_CASES = dense_cases.fa_verify_chain_cases(
        "fa4", cuda_graph=True
    )
    EAGLE_DRAFT_EXTEND_V2_RUNNER_CASES = (
        dense_cases.draft_extend(
            "fa4", "runner_fa4_eagle_draft_extend_v2_cuda_graph_runner_fixed_tokens"
        ),
    )
    EAGLE_DRAFT_RUNNER_CASES = (
        (
            dense_cases.decode(
                "fa4",
                "runner_fa4_eagle_draft_decode_cuda_graph_chain",
                prefix_lens=(4, 7),
            ),
            1,
            3,
        ),
    )
    FROZEN_KV_MTP_RUNNER_CASES = (
        dense_cases.decode(
            "fa4", "runner_fa4_frozen_kv_mtp_decode_cuda_graph", prefix_lens=(4, 7)
        ),
    )
    SPLIT_OP_CASES = dense_cases.split_op_cases("fa4")

    LAYOUT_ROBUSTNESS_CASES = dense_cases.layout_cases("fa4")
    LAYOUT_KNOWN_FAILURES = {
        ("layout_extend_two_request_ragged", "non_monotonic_extend"): (
            "FA4 inherits FA3's prefill metadata assumption that "
            "out_cache_loc is monotonic within an extend."
        ),
    }


@unittest.skipIf(not torch.cuda.is_available(), "CUDA is required")
@unittest.skipIf(not is_sm100_or_sm110_supported(), "SM100/SM110 Gemma head-dim routes")
class TestFA4GemmaHeadDims(CustomTestCase):
    """Gemma head widths through the fa4 backend on SM100: 256 (Gemma-2/3/4
    sliding and Gemma-3 global layers) and 512 (Gemma-4 global layers)."""

    HIDDEN_SIZE = 512
    # The head_dim 512 route (the MLA kernel's GQA entry) is BF16 only.
    DTYPE = torch.bfloat16
    CASES = make_dense_cases("fa4")

    def _fixture(self, case, head_dim):
        return build_dense_attention_fixture(
            self,
            case,
            head_dim=head_dim,
            hidden_size=self.HIDDEN_SIZE,
            dtype=self.DTYPE,
        )

    def test_head_dim_256_and_512_match_reference(self):
        for head_dim in (256, 512):
            for case in self.CASES:
                # Gemma-4 global layers have no window; FA4 has none at 512 on SM100.
                if head_dim == 512 and case.sliding_window_size is not None:
                    continue
                with self.subTest(head_dim=head_dim, case=case.name):
                    run_dense_attention_case(
                        self,
                        case,
                        head_dim=head_dim,
                        hidden_size=self.HIDDEN_SIZE,
                        dtype=self.DTYPE,
                    )

    def test_image_mask_applies_to_sliding_layers_only(self):
        """Gemma-4 keeps full-attention layers causal on image prefills (HF);
        DiffusionGemma (sliding_layers_only=False) masks every layer."""
        case = DenseAttentionCase(
            name="image_extend",
            backend="fa4",
            forward_mode=ForwardMode.EXTEND,
            num_heads=4,
            num_kv_heads=2,
            page_size=16,
            prefix_lens=(0, 4),
            extend_lens=(10, 6),
        )
        spans = [(2, 6), (5, 8)]
        ranges = torch.full((case.num_input_tokens, 2), -1, dtype=torch.int32)
        masks = []
        offset = 0
        for prefix, length, (begin, end) in zip(
            case.prefix_lens, case.extend_lens, spans
        ):
            ranges[offset + begin - prefix : offset + end + 1 - prefix] = torch.tensor(
                [begin, end], dtype=torch.int32
            )
            offset += length
            mask = torch.ones(length, prefix + length, dtype=torch.bool).tril(
                diagonal=prefix
            )
            mask[begin - prefix : end + 1 - prefix, begin : end + 1] = True
            masks.append(mask)

        for head_dim, sliding_layers_only in ((512, True), (256, True), (256, False)):
            with self.subTest(
                head_dim=head_dim, sliding_layers_only=sliding_layers_only
            ):
                fixture = self._fixture(case, head_dim)
                backend = fixture.backend
                with (
                    torch.no_grad(),
                    forward_context(ForwardContext(attn_backend=backend)),
                ):
                    backend.init_forward_metadata(fixture.forward_batch)
                    backend.forward_metadata.image_token_ranges = ranges.to(
                        fixture.input_hidden.device
                    )
                    backend.forward_metadata.image_mask_sliding_layers_only = (
                        sliding_layers_only
                    )
                    actual = fixture.actual_module(
                        fixture.input_hidden, fixture.forward_batch
                    )
                # The fixture layer has no sliding window: a full-attention layer.
                expected = (
                    expected_dense_fixture_output(fixture)
                    if sliding_layers_only
                    else dense_attention_reference_with_custom_mask(
                        fixture.reference_module,
                        case,
                        fixture.prefix_hidden,
                        fixture.input_hidden,
                        masks,
                    )
                )
                torch.testing.assert_close(
                    actual, expected, atol=DENSE_ATOL, rtol=DENSE_RTOL
                )


if __name__ == "__main__":
    unittest.main()
