"""Dense attention tests shared by FA3 and FA4."""

from sglang.test.kits.attention_unittest import case_checks
from sglang.test.kits.attention_unittest.attention_methods.dense_attention import (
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


class FlashAttentionMixin:
    def test_layout_robustness_cases(self):
        case_checks.check_layouts(
            self,
            self.LAYOUT_ROBUSTNESS_CASES,
            run_dense_attention_case,
            known_failures=self.LAYOUT_KNOWN_FAILURES,
            head_dim=self.HEAD_DIM,
            hidden_size=self.HIDDEN_SIZE,
        )

    def test_projected_dense_attention_cases(self):
        case_checks.run_cases(
            self,
            self.CASES,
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

    def test_runner_mode_eagle_draft_extend_v2_cuda_graph_cases(self):
        case_checks.check_draft_extend(
            self,
            self.DRAFT_EXTEND_V2_CUDA_GRAPH_CASES,
            run_dense_draft_extend_v2_cuda_graph_case,
            head_dim=self.HEAD_DIM,
            hidden_size=self.HIDDEN_SIZE,
        )

    def test_runner_mode_eagle_draft_extend_v2_cuda_graph_runner_cases(self):
        case_checks.run_cases(
            self,
            self.EAGLE_DRAFT_EXTEND_V2_RUNNER_CASES,
            run_dense_eagle_draft_extend_v2_cuda_graph_runner_case,
            head_dim=self.HEAD_DIM,
            hidden_size=self.HIDDEN_SIZE,
        )

    def test_runner_mode_eagle_draft_cuda_graph_runner_cases(self):
        case_checks.check_eagle_draft(
            self,
            self.EAGLE_DRAFT_RUNNER_CASES,
            run_dense_eagle_draft_cuda_graph_runner_case,
            head_dim=self.HEAD_DIM,
            hidden_size=self.HIDDEN_SIZE,
        )

    def test_runner_mode_frozen_kv_mtp_cuda_graph_runner_cases(self):
        case_checks.run_cases(
            self,
            self.FROZEN_KV_MTP_RUNNER_CASES,
            run_dense_frozen_kv_mtp_cuda_graph_runner_case,
            head_dim=self.HEAD_DIM,
            hidden_size=self.HIDDEN_SIZE,
        )

    def test_runner_mode_spec_verify_cases(self):
        for case, spec_kind in self.SPEC_VERIFY_CHAIN_CASES:
            with self.subTest(
                case=case.name, backend=case.backend, spec_kind=spec_kind
            ):
                run_dense_spec_verify_case(
                    self,
                    case,
                    topk=1,
                    spec_kind=spec_kind,
                    head_dim=self.HEAD_DIM,
                    hidden_size=self.HIDDEN_SIZE,
                )

    def test_runner_mode_spec_verify_cuda_graph_cases(self):
        for case, spec_kind in self.SPEC_VERIFY_CHAIN_CUDA_GRAPH_CASES:
            with self.subTest(
                case=case.name, backend=case.backend, spec_kind=spec_kind
            ):
                run_dense_spec_verify_cuda_graph_case(
                    self,
                    case,
                    topk=1,
                    spec_kind=spec_kind,
                    head_dim=self.HEAD_DIM,
                    hidden_size=self.HIDDEN_SIZE,
                )
