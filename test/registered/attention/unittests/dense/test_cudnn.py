import unittest

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.cudnn_backend import has_cudnn
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.utils import get_device_capability, is_flashinfer_available
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kits.attention_unittest import dense_cases
from sglang.test.kits.attention_unittest.attention_methods.dense_attention import (
    DENSE_ATOL,
    DENSE_RTOL,
    DenseAttentionCase,
    build_dense_attention_fixture,
    dense_attention_reference_with_custom_mask,
    expected_dense_fixture_output,
    make_swa_no_prefix_input_config_cases,
    make_swa_prefix_input_config_cases,
    run_dense_attention_case,
    run_dense_fixture_eager,
)
from sglang.test.kits.attention_unittest.runner_modes.cuda_graph_decode_runner import (
    run_dense_cuda_graph_decode_case,
)
from sglang.test.kits.attention_unittest.runner_modes.split_op_runner import (
    run_dense_split_op_extend_case,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=45, stage="base-b", runner_config="1-gpu-large")


def _cudnn_gpu_available() -> bool:
    if not (torch.cuda.is_available() and is_flashinfer_available() and has_cudnn()):
        return False
    major, _ = get_device_capability()
    return major is not None and major >= 8


@unittest.skipUnless(
    _cudnn_gpu_available(),
    "CUDA SM80+, flashinfer, and nvidia-cudnn-frontend are required",
)
class TestCudnnDenseAttentionBackendCorrectness(CustomTestCase):
    HEAD_DIM = 128
    HIDDEN_SIZE = 256
    MAX_CONTEXT_LEN = 128

    CASES = (
        DenseAttentionCase(
            name="cudnn_mha_extend_zero_prefix",
            backend="cudnn",
            forward_mode=ForwardMode.EXTEND,
            num_heads=4,
            num_kv_heads=4,
            page_size=16,
            prefix_lens=(0, 0, 0),
            extend_lens=(15, 16, 17),
        ),
        DenseAttentionCase(
            name="cudnn_gqa_extend_prefix_page_boundary",
            backend="cudnn",
            forward_mode=ForwardMode.EXTEND,
            num_heads=8,
            num_kv_heads=2,
            page_size=32,
            prefix_lens=(0, 31, 33, 64),
            extend_lens=(40, 2, 30, 17),
        ),
        DenseAttentionCase(
            name="cudnn_mqa_extend_page64_prefix",
            backend="cudnn",
            forward_mode=ForwardMode.EXTEND,
            num_heads=8,
            num_kv_heads=1,
            page_size=64,
            prefix_lens=(48, 64),
            extend_lens=(20, 15),
        ),
    ) + dense_cases.decode_cases("cudnn", prefix="cudnn")

    CUDA_GRAPH_CASES = dense_cases.decode_cases("cudnn") + (
        dense_cases.decode(
            "cudnn",
            "runner_cuda_graph_cudnn_gqa_decode_page64",
            prefix_lens=(63, 64, 95),
            num_kv_heads=2,
            page_size=64,
        ),
    )
    SPLIT_OP_CASES = dense_cases.split_op_cases("cudnn")
    SWA_CASES = (
        make_swa_no_prefix_input_config_cases("cudnn")
        + make_swa_prefix_input_config_cases("cudnn")
        + dense_cases.swa_decode_cases("cudnn")
    )
    LAYOUT_ROBUSTNESS_CASES = dense_cases.layout_cases("cudnn")

    def test_projected_dense_attention_cases(self):
        for dtype in (torch.bfloat16, torch.float16):
            for hnd in (False, True):
                for case in self.CASES:
                    with (
                        self.subTest(case=case.name, dtype=dtype, hnd=hnd),
                        envs.SGLANG_USE_HND_KVCACHE.override(hnd),
                        torch.no_grad(),
                    ):
                        run_dense_attention_case(
                            self,
                            case,
                            head_dim=self.HEAD_DIM,
                            hidden_size=self.HIDDEN_SIZE,
                            max_context_len=self.MAX_CONTEXT_LEN,
                            dtype=dtype,
                        )

    def test_runner_mode_cuda_graph_decode_cases(self):
        for dtype in (torch.bfloat16, torch.float16):
            for case in self.CUDA_GRAPH_CASES:
                with self.subTest(case=case.name, dtype=dtype):
                    run_dense_cuda_graph_decode_case(
                        self,
                        case,
                        head_dim=self.HEAD_DIM,
                        hidden_size=self.HIDDEN_SIZE,
                        max_context_len=self.MAX_CONTEXT_LEN,
                        dtype=dtype,
                    )

    def test_runner_mode_split_op_extend_cases(self):
        for case, static_num_tokens in self.SPLIT_OP_CASES:
            for breakable in (False, True):
                with self.subTest(case=case.name, runner="bcg" if breakable else "pcg"):
                    run_dense_split_op_extend_case(
                        self,
                        case,
                        breakable=breakable,
                        static_num_tokens=static_num_tokens,
                        head_dim=self.HEAD_DIM,
                        hidden_size=self.HIDDEN_SIZE,
                        max_context_len=self.MAX_CONTEXT_LEN,
                        dtype=torch.bfloat16,
                    )

    def test_sliding_window_extend_and_decode(self):
        for case in self.SWA_CASES:
            with self.subTest(case=case.name), torch.no_grad():
                run_dense_attention_case(
                    self,
                    case,
                    head_dim=self.HEAD_DIM,
                    hidden_size=self.HIDDEN_SIZE,
                    max_context_len=self.MAX_CONTEXT_LEN,
                    dtype=torch.bfloat16,
                )

    def test_encoder_only_bidirectional_extend(self):
        case = DenseAttentionCase(
            name="cudnn_encoder_only_extend",
            backend="cudnn",
            forward_mode=ForwardMode.EXTEND,
            num_heads=8,
            num_kv_heads=2,
            page_size=16,
            prefix_lens=(0, 0),
            extend_lens=(12, 20),
        )
        fixture = build_dense_attention_fixture(
            self,
            case,
            head_dim=self.HEAD_DIM,
            hidden_size=self.HIDDEN_SIZE,
            max_context_len=self.MAX_CONTEXT_LEN,
            dtype=torch.bfloat16,
        )
        fixture.actual_module.attn.attn_type = AttentionType.ENCODER_ONLY
        actual = run_dense_fixture_eager(fixture)

        masks = [
            torch.ones((n, n), dtype=torch.bool, device=fixture.input_hidden.device)
            for n in case.extend_lens
        ]
        bidir_expected = dense_attention_reference_with_custom_mask(
            fixture.reference_module,
            case,
            fixture.prefix_hidden,
            fixture.input_hidden,
            masks,
        )
        torch.testing.assert_close(
            actual, bidir_expected, atol=DENSE_ATOL, rtol=DENSE_RTOL
        )
        self.assertFalse(
            torch.allclose(
                actual,
                expected_dense_fixture_output(fixture),
                atol=DENSE_ATOL,
                rtol=DENSE_RTOL,
            )
        )

    def test_layout_robustness_cases(self):
        # `non_monotonic_extend` permutes token slots inside a 16-token page,
        # violating the contiguous intra-page contract of page_size >= 16 paged
        # KV readers (cf. FA3/FA4); test `interleaved_pages` here.
        for case in self.LAYOUT_ROBUSTNESS_CASES:
            with (
                self.subTest(case=case.name, layout="interleaved_pages"),
                torch.no_grad(),
            ):
                run_dense_attention_case(
                    self,
                    case,
                    head_dim=self.HEAD_DIM,
                    hidden_size=self.HIDDEN_SIZE,
                    max_context_len=self.MAX_CONTEXT_LEN,
                    dtype=torch.bfloat16,
                    loc_layout="interleaved_pages",
                )


if __name__ == "__main__":
    unittest.main()
