import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

register_cpu_ci(est_time=2, suite="base-a-test-cpu")
maybe_stub_sgl_kernel()

from sglang.srt.model_executor.forward_mode import CaptureHiddenMode
from sglang.srt.speculative import multi_layer_eagle_worker_v2 as worker_module
from sglang.srt.speculative.multi_layer_eagle_draft_extend_cuda_graph_runner import (
    MultiLayerEagleMultiStepDraftExtendCudaGraphRunner,
    OneGraphMultiLayerEagleMultiStepDraftExtendCudaGraphRunner,
)
from sglang.srt.speculative.multi_layer_eagle_worker_v2 import (
    _rotate_mm_input_embeds,
    compute_boundary_kv_front_tokens,
    draft_step_capture_mode,
    select_multi_layer_draft_extend_graph_runner_cls,
)


class TestMultiLayerEagleCaptureMode(CustomTestCase):
    def test_combined_graph_needs_metadata_support_at_every_step(self):
        def backend(captured=False, staged=False):
            return SimpleNamespace(
                draft_extend_metadata_captured_in_graph=lambda: captured,
                supports_draft_extend_metadata_staging=staged,
            )

        captured, staged = backend(captured=True), backend(staged=True)
        for backends, npu, expected in (
            (
                [captured, staged],
                False,
                OneGraphMultiLayerEagleMultiStepDraftExtendCudaGraphRunner,
            ),
            (
                [captured, backend()],
                False,
                MultiLayerEagleMultiStepDraftExtendCudaGraphRunner,
            ),
            (
                [staged, captured],
                True,
                MultiLayerEagleMultiStepDraftExtendCudaGraphRunner,
            ),
        ):
            runners = [SimpleNamespace(attn_backend=b) for b in backends]
            with self.subTest(npu=npu, expected=expected):
                self.assertIs(
                    select_multi_layer_draft_extend_graph_runner_cls(
                        runners, is_npu_device=npu
                    ),
                    expected,
                )

    def test_boundary_kv_repair_needs_matching_hybrid_chain(self):
        for topk, steps, hybrid, width, front in (
            (1, 3, True, 8, 5),
            (1, 3, False, 8, 0),
            (1, 3, True, 16, 0),
            (2, 3, True, 8, 0),
            (1, 1, True, 8, 0),
        ):
            with self.subTest(topk=topk, steps=steps, hybrid=hybrid, width=width):
                self.assertEqual(
                    compute_boundary_kv_front_tokens(
                        topk=topk,
                        num_steps=steps,
                        holds_state_slots=hybrid,
                        target_hidden_size=width,
                        draft_hidden_size=8,
                        conv_kernel_size=3,
                    ),
                    front,
                )

    def test_parallel_mtp_boundary_kv_repair_requires_private_kv(self):
        """Widen parallel MTP draft extend only when history can be rewritten."""
        runner = SimpleNamespace(
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(architectures=["MiMoV2MTP"]),
            ),
            draft_attention_backend="fa4",
            runner_ids=SimpleNamespace(is_fused_draft=False),
        )
        memory = SimpleNamespace(disable_radix_cache=True)
        with patch.multiple(
            worker_module,
            get_memory=lambda: memory,
            get_schedule=lambda: SimpleNamespace(chunked_prefill_size=-1),
            get_serving=lambda: SimpleNamespace(enable_streaming_session=False),
            get_disagg=lambda: SimpleNamespace(disaggregation_mode="null"),
            attention_backends=lambda: ("fa4", "fa4"),
        ):
            for disable_radix_cache, front in ((True, 2), (False, 0)):
                with self.subTest(disable_radix_cache=disable_radix_cache):
                    memory.disable_radix_cache = disable_radix_cache
                    self.assertEqual(
                        compute_boundary_kv_front_tokens(
                            topk=1,
                            num_steps=3,
                            holds_state_slots=False,
                            target_hidden_size=8,
                            draft_hidden_size=8,
                            conv_kernel_size=0,
                            parallel_mtp_repair=(
                                worker_module._supports_parallel_mtp_boundary_repair(
                                    runner
                                )
                            ),
                        ),
                        front,
                    )

    def test_last_chain_depth_captures_nothing(self):
        modes = [
            draft_step_capture_mode(
                chain_mtp_hidden_states=True,
                step=step,
                num_steps=3,
                mode=CaptureHiddenMode.FULL,
            )
            for step in range(3)
        ]
        self.assertEqual(
            modes,
            [CaptureHiddenMode.FULL, CaptureHiddenMode.FULL, CaptureHiddenMode.NULL],
        )

    def test_non_chain_depths_keep_their_mode(self):
        self.assertEqual(
            draft_step_capture_mode(
                chain_mtp_hidden_states=False,
                step=2,
                num_steps=3,
                mode=CaptureHiddenMode.LAST,
            ),
            CaptureHiddenMode.LAST,
        )

    def test_rotate_mm_input_embeds_multi_request_and_padded_tail(self):
        embeds = torch.arange(20, dtype=torch.float32).view(5, 4)
        start_loc = torch.tensor([0, 3])
        seq_lens = torch.tensor([3, 2])
        seq_lens_cpu = [3, 2]

        rotated_cpu = _rotate_mm_input_embeds(embeds, start_loc, seq_lens, seq_lens_cpu)
        rotated_fallback = _rotate_mm_input_embeds(embeds, start_loc, seq_lens)

        torch.testing.assert_close(rotated_cpu[:2], embeds[1:3])
        torch.testing.assert_close(rotated_cpu[3:4], embeds[4:5])
        torch.testing.assert_close(rotated_fallback[:2], embeds[1:3])
        torch.testing.assert_close(rotated_fallback[3:4], embeds[4:5])

        padded = torch.cat([rotated_cpu, torch.zeros(3, 4)], dim=0)
        padded[2] = torch.full((4,), 100.0)
        padded[4] = torch.full((4,), 200.0)
        next_rotated = _rotate_mm_input_embeds(
            padded[: embeds.shape[0]], start_loc, seq_lens, seq_lens_cpu
        )
        torch.testing.assert_close(next_rotated[0], embeds[2])
        torch.testing.assert_close(next_rotated[1], torch.full((4,), 100.0))
        torch.testing.assert_close(next_rotated[3], torch.full((4,), 200.0))


if __name__ == "__main__":
    unittest.main()
