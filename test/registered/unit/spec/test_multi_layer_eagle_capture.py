import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

register_cpu_ci(est_time=2, suite="base-a-test-cpu")
maybe_stub_sgl_kernel()

from sglang.srt.model_executor import graph_memory_usage
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode
from sglang.srt.speculative import multi_layer_eagle_worker_v2 as eagle
from sglang.srt.speculative.multi_layer_eagle_worker_v2 import (
    _rotate_mm_input_embeds,
    draft_step_capture_mode,
)


class TestMultiLayerEagleCaptureMode(CustomTestCase):
    def test_combined_graph_needs_metadata_support_at_every_step(self):
        def backend(captured=False, staged=False):
            return SimpleNamespace(
                draft_extend_metadata_captured_in_graph=lambda: captured,
                supports_draft_extend_metadata_staging=staged,
            )

        captured, staged = backend(captured=True), backend(staged=True)
        combined = SimpleNamespace(runners=[SimpleNamespace()])
        per_step = SimpleNamespace(runners=[SimpleNamespace()])
        for backends, npu, expected in (
            ([captured, staged], False, combined),
            ([captured, backend()], False, per_step),
            ([staged, captured], True, per_step),
        ):
            worker = SimpleNamespace(
                draft_runner_list=[SimpleNamespace(attn_backend=b) for b in backends],
                device="cpu",
                gpu_id=0,
            )
            with (
                self.subTest(npu=npu, expected=expected),
                eagle.envs.SGLANG_DISABLE_DRAFT_EXTEND_CUDA_GRAPH.override(False),
                patch.object(
                    graph_memory_usage,
                    "get_available_gpu_memory",
                    Mock(return_value=0),
                ),
                patch.multiple(
                    eagle,
                    _is_cpu=False,
                    _is_npu=npu,
                    check_cuda_graph_backend=Mock(return_value=False),
                    OneGraphMultiLayerEagleMultiStepDraftExtendCudaGraphRunner=Mock(
                        return_value=combined
                    ),
                    MultiLayerEagleMultiStepDraftExtendCudaGraphRunner=Mock(
                        return_value=per_step
                    ),
                ),
            ):
                eagle.MultiLayerEagleDraftWorker._capture_cuda_graphs(worker)
                self.assertIs(worker.cuda_graph_runner_for_draft_extend, expected)

    def test_boundary_kv_repair_needs_matching_hybrid_chain(self):
        pool = Mock(holds_state_slots=True, req_to_token=torch.empty(4, 16))
        target = Mock()
        target.model_config.hidden_size = 8
        target.token_to_kv_pool.layer_router.part_view.return_value.mamba_cache.conv = [
            torch.empty(4, 1, 3, 8)
        ]
        draft = Mock(dtype=torch.float32)
        draft.model_config.hidden_size = 8
        worker = SimpleNamespace(
            device="cpu",
            draft_runner_list=[draft],
            req_to_token_pool=pool,
            target_worker=SimpleNamespace(model_runner=target),
        )
        for topk, steps, hybrid, width, front in (
            (1, 3, True, 8, 5),
            (1, 3, False, 8, 0),
            (1, 3, True, 16, 0),
            (2, 3, True, 8, 0),
            (1, 1, True, 8, 0),
        ):
            with self.subTest(topk=topk, steps=steps, hybrid=hybrid, width=width):
                worker.topk, worker.speculative_num_steps = topk, steps
                pool.holds_state_slots = hybrid
                target.model_config.hidden_size = width
                eagle.MultiLayerEagleDraftWorker._init_boundary_kv_fix_state(worker)
                self.assertEqual(worker.draft_extend_num_front_tokens, front)
                if front:
                    self.assertEqual(
                        worker.boundary_kv_stash_hiddens.shape, (4, front, 8)
                    )
                else:
                    self.assertIsNone(worker.boundary_kv_stash_hiddens)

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
