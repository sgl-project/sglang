import math
import unittest

import torch

from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.kits.attention_unittest import dense_cases
from sglang.test.kits.attention_unittest.attention_methods.dense_attention import (
    DenseAttentionCase,
    build_dense_attention_fixture,
    make_dense_cases,
    run_dense_attention_case,
)
from sglang.test.kits.attention_unittest.runner_modes.cuda_graph_decode_runner import (
    run_dense_cuda_graph_decode_case,
)
from sglang.test.kits.attention_unittest.runner_modes.speculative_draft_extend_runner import (
    run_dense_draft_extend_v2_cuda_graph_case,
    run_dense_eagle_draft_extend_v2_cuda_graph_runner_case,
)
from sglang.test.kits.attention_unittest.runner_modes.speculative_draft_runner import (
    run_dense_eagle_draft_cuda_graph_runner_case,
    run_dense_frozen_kv_mtp_cuda_graph_runner_case,
)
from sglang.test.kits.attention_unittest.runner_modes.speculative_target_verify_runner import (
    run_dense_spec_verify_case,
    run_dense_spec_verify_cuda_graph_case,
)
from sglang.test.kits.attention_unittest.runner_modes.split_op_runner import (
    run_dense_split_op_extend_case,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=37, stage="base-b", runner_config="4-gpu-b200")
register_cuda_ci(est_time=18, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=25, suite="base-b-test-1-gpu-large-amd")


@unittest.skipIf(not torch.cuda.is_available(), "CUDA is required")
class TestTritonDenseAttentionBackendCorrectness(CustomTestCase):
    CASES = make_dense_cases("triton")
    CUDA_GRAPH_CASES = dense_cases.decode_cases("triton")
    SPLIT_OP_CASES = dense_cases.split_op_cases("triton")
    SPEC_VERIFY_CASES = dense_cases.verify_cases("triton")
    SPEC_VERIFY_CUDA_GRAPH_CASES = dense_cases.verify_cases("triton", cuda_graph=True)
    DRAFT_EXTEND_V2_CUDA_GRAPH_CASES = (
        dense_cases.draft_extend(
            "triton", "runner_cuda_graph_eagle_draft_extend_v2_fixed_tokens"
        ),
    )
    EAGLE_DRAFT_EXTEND_V2_RUNNER_CASES = (
        dense_cases.draft_extend(
            "triton", "runner_eagle_draft_extend_v2_cuda_graph_runner_fixed_tokens"
        ),
    )
    EAGLE_DRAFT_RUNNER_CASES = dense_cases.eagle_draft_cases("triton")
    FROZEN_KV_MTP_RUNNER_CASES = (
        dense_cases.decode(
            "triton", "runner_frozen_kv_mtp_decode_cuda_graph", prefix_lens=(4, 7)
        ),
    )

    @torch.no_grad()
    def test_dcp_decode_weights_shards_by_local_lse(self):
        """DCP decode must not return zeros where Lean attention is eligible."""

        # This rank owns 1024 keys of row 0 and none of row 1.
        # The peer has triple the softmax mass and V=0.
        class Group:
            world_size = 2
            rank_in_group = 1

            def all_gather(self, x, dim):
                if dim == 0:
                    self.local_lse = x
                peer = torch.full_like(x, math.log(3 * 1024)) if dim == 0 else x
                return torch.cat((x, peer), dim=dim)

            def all_reduce(self, x):
                return x

        case = DenseAttentionCase(
            name="dcp_decode",
            backend="triton",
            forward_mode=ForwardMode.DECODE,
            num_heads=8,
            num_kv_heads=2,
            page_size=1,
            prefix_lens=(2047, 0),
        )
        group = Group()
        with get_parallel().override(
            attn_tp_size=2, attn_dcp_size=2, attn_dcp_rank=1, dcp_group=group
        ):
            fixture = build_dense_attention_fixture(
                self, case, head_dim=64, max_context_len=2048
            )
            backend = fixture.backend
            backend.enable_lean_attention = True
            backend.init_forward_metadata(fixture.forward_batch)
            # Stale split results must not reach the merge.
            backend.forward_metadata.attn_logits.fill_(100)
            backend.forward_metadata.attn_lse.fill_(100)
            kv = backend.kv_layers.read(0)
            kv.key().zero_()
            kv.value().fill_(2)
            layer = RadixAttention(
                num_heads=4, head_dim=64, scaling=0.125, num_kv_heads=2, layer_id=0
            )
            q = kv.key().new_zeros(2, 4 * 64)
            out = backend.forward_decode(
                q, None, None, layer, fixture.forward_batch, save_kv_cache=False
            )
        expected = torch.zeros_like(q)
        expected[0] = 0.5
        torch.testing.assert_close(out, expected)
        self.assertTrue(torch.isneginf(group.local_lse[1]).all())

    def test_projected_dense_attention_cases(self):
        for case in self.CASES:
            with self.subTest(case=case.name, backend=case.backend):
                run_dense_attention_case(self, case)

    # Layout-robustness: re-run a representative extend + decode under
    # non-tidy `(req_to_token, out_cache_loc)` mappings. The fixture's
    # default contiguous layout uses
    # `_token_loc(req_idx, pos) = page_size + req_idx * max_ctx + pos`,
    # which is affine in `pos` — it hides any backend bug that assumes
    # `out_cache_loc` is monotonic within a request, or that a request's
    # pages occupy a contiguous physical range. Production allocators
    # routinely produce non-tidy `out_cache_loc` after fragmentation,
    # so these layouts catch a class of metadata-derivation bugs the
    # default layout doesn't exercise. The reference doesn't change —
    # it computes attention from projected Q/K/V directly without
    # reading the cache.
    LAYOUT_ROBUSTNESS_CASES = dense_cases.layout_cases("triton")

    def test_layout_robustness_cases(self):
        for case in self.LAYOUT_ROBUSTNESS_CASES:
            # shuffled_pages is the default for all tests now, so it's
            # already covered by `test_projected_dense_attention_cases`.
            # The opt-in matrix here exercises the more aggressive
            # interleaved_pages + non_monotonic_extend layouts.
            for layout in (
                "interleaved_pages",
                "non_monotonic_extend",
            ):
                if layout == "non_monotonic_extend" and case.forward_mode.is_decode():
                    # decode has no extend tokens to scatter
                    continue
                with self.subTest(case=case.name, layout=layout):
                    run_dense_attention_case(self, case, loc_layout=layout)

    def test_runner_mode_cuda_graph_decode_cases(self):
        for case in self.CUDA_GRAPH_CASES:
            with self.subTest(case=case.name, backend=case.backend):
                run_dense_cuda_graph_decode_case(self, case)

    @unittest.skipIf(
        is_hip(),
        "split-op extend runner exercises the piecewise-CUDA-graph path "
        "(TcPiecewiseForwardContext.num_tokens), which is not wired on ROCm.",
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
                )

    def test_runner_mode_spec_verify_cuda_graph_cases(self):
        for case, topk, spec_kind in self.SPEC_VERIFY_CUDA_GRAPH_CASES:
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
                )

    def test_runner_mode_eagle_draft_extend_v2_cuda_graph_cases(self):
        # pad_ratio is expressed as the captured batch size relative to the
        # case's real batch size: 1.0x = no padding, 2.0x = 50% padded, etc.
        for case in self.DRAFT_EXTEND_V2_CUDA_GRAPH_CASES:
            for pad_style in ("small_real", "prod_fill"):
                for capture_bs in (
                    case.batch_size,
                    case.batch_size * 2,
                    case.batch_size * 4,
                ):
                    with self.subTest(
                        case=case.name,
                        backend=case.backend,
                        pad_style=pad_style,
                        capture_bs=capture_bs,
                    ):
                        run_dense_draft_extend_v2_cuda_graph_case(
                            self,
                            case,
                            cuda_graph_capture_batch_size=capture_bs,
                            pad_style=pad_style,
                        )

    def test_runner_mode_eagle_draft_extend_v2_cuda_graph_runner_cases(self):
        for case in self.EAGLE_DRAFT_EXTEND_V2_RUNNER_CASES:
            with self.subTest(case=case.name, backend=case.backend):
                run_dense_eagle_draft_extend_v2_cuda_graph_runner_case(self, case)

    def test_runner_mode_eagle_draft_cuda_graph_runner_cases(self):
        for case, topk, num_draft_tokens in self.EAGLE_DRAFT_RUNNER_CASES:
            with self.subTest(case=case.name, backend=case.backend, topk=topk):
                run_dense_eagle_draft_cuda_graph_runner_case(
                    self,
                    case,
                    topk=topk,
                    speculative_num_draft_tokens=num_draft_tokens,
                )

    def test_runner_mode_frozen_kv_mtp_cuda_graph_runner_cases(self):
        for case in self.FROZEN_KV_MTP_RUNNER_CASES:
            with self.subTest(case=case.name, backend=case.backend):
                run_dense_frozen_kv_mtp_cuda_graph_runner_case(self, case)


if __name__ == "__main__":
    unittest.main()
